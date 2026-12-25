#pragma once
// Inkling-2 vision encoder (mmproj GGUF: projector_type == "inkling2v").
// 23 ViT blocks, D=1024, FF=4096, NH=16, HD=64, patch=20, merge=2, image_size=640 (32x32 learned pos),
// CLS token at pos (0, 0) + 1-indexed adjacent-pair 2D axial RoPE (col+1 on dims 0..31, row+1 on dims 32..63, theta=10000),
// pre-LayerNorm (eps=1e-5), LayerScale (ls1, ls2), exact-erf GELU, 2x2 patch-major merge, 2-layer MLP projector (mm.1 -> erf_gelu -> mm.2).
#include "model/vision/tower.cuh"

namespace vis_ink2 {
static constexpr int D = 1024, FF = 4096, NH = 16, HD = 64, NL = 23, PS = 20, MG = 2, PGRID = 32, PDIM = 1200, MERGE_D = 4096;
static constexpr float EPS = 1e-5f, THETA = 10000.0f;

static inline float bf16_to_f(uint16_t u) { uint32_t w = (uint32_t)u << 16; float f; memcpy(&f, &w, 4); return f; }

static std::vector<float> deq_f32(const Gguf& g, const std::string& nm) {
  const Tensor& t = g.tensors.at(nm);
  size_t n = 1; for (auto d : t.dims) n *= d;
  std::vector<float> out(n);
  const uint8_t* src = g.base + g.data_start + t.off;
  if (t.type == 0) {
    memcpy(out.data(), src, n * 4);
  } else if (t.type == 1) {
    const half* p = (const half*)src;
    for (size_t i = 0; i < n; i++) out[i] = __half2float(p[i]);
  } else if (t.type == 30) {
    const uint16_t* p = (const uint16_t*)src;
    for (size_t i = 0; i < n; i++) out[i] = bf16_to_f(p[i]);
  } else if (t.type == 8) {
    const size_t nb = n / 32;
#pragma omp parallel for
    for (size_t b = 0; b < nb; b++) {
      const uint8_t* bp = src + b * 34;
      const float d = f16_to_f32(*(const uint16_t*)bp);
      const int8_t* qs = (const int8_t*)(bp + 2);
      for (int j = 0; j < 32; j++) out[b * 32 + j] = d * (float)qs[j];
    }
  } else {
    fprintf(stderr, "inkling2_tower: unsupported tensor type %d for %s\n", t.type, nm.c_str()); exit(1);
  }
  return out;
}

static float* up_f32_opt(const Gguf& g, const std::string& nm) {
  if (!g.tensors.count(nm)) return nullptr;
  auto v = deq_f32(g, nm);
  return (float*)dev_upload(v.data(), v.size() * 4);
}
static __nv_bfloat16* up_bf16(const Gguf& g, const std::string& nm) {
  auto v = deq_f32(g, nm);
  std::vector<__nv_bfloat16> b(v.size());
#pragma omp parallel for
  for (size_t i = 0; i < v.size(); i++) b[i] = __float2bfloat16(v[i]);
  return (__nv_bfloat16*)dev_upload(b.data(), b.size() * 2);
}

// Patchify raw RGB u8 [H, W, 3] with mtmd_image_preprocessor_inkling2v border rule:
// valid (y < ch && x < cw): (u8 - 127.5) / 127.5; padded border: (-1.0 - 127.5) / 127.5.
__global__ void __launch_bounds__(256) patchify_u8_k(const uint8_t* pix, __nv_bfloat16* out, int gh, int gw, int ch_h, int cw_w) {
  const int t = blockIdx.x, py = t / gw, px = t % gw, W = gw * PS;
  __nv_bfloat16* row = out + (size_t)t * PDIM;
  for (int k = threadIdx.x; k < PDIM; k += 256) {
    const int c = k / (PS * PS), rem = k % (PS * PS), ky = rem / PS, kx = rem % PS;
    const int y = py * PS + ky, x = px * PS + kx;
    const float v = (y < ch_h && x < cw_w)
                  ? (((float)pix[((size_t)y * W + x) * 3 + c] - 127.5f) * (1.0f / 127.5f))
                  : (-128.5f / 127.5f);
    row[k] = __float2bfloat16(v);
  }
}

__global__ void __launch_bounds__(256) patchify_f32_k(const float* pix, __nv_bfloat16* out, int H, int W, int gw) {
  const int t = blockIdx.x, py = t / gw, px = t % gw;
  __nv_bfloat16* row = out + (size_t)t * PDIM;
  for (int k = threadIdx.x; k < PDIM; k += 256) {
    const int c = k / (PS * PS), rem = k % (PS * PS), ky = rem / PS, kx = rem % PS;
    const int y = py * PS + ky, x = px * PS + kx;
    row[k] = __float2bfloat16(pix[((size_t)c * H + y) * W + x]);
  }
}

// Build X [1 + gh*gw, D]: row 0 = cls_vec; row 1 + py*gw + px = T[t] + bilinear_clamp(pos_tab[32, 32, D]).
__global__ void __launch_bounds__(256) stem_cls_pos_k(float* X, const float* T, const float* pos_tab, const float* cls_vec, int gh, int gw) {
  const int r = blockIdx.x;
  float* dst = X + (size_t)r * D;
  if (r == 0) {
    for (int c = threadIdx.x; c < D; c += 256) dst[c] = cls_vec[c];
    return;
  }
  const int t = r - 1, py = t / gw, px = t % gw;
  const float* src = T + (size_t)t * D;
  if (gh == PGRID && gw == PGRID) {
    const float* pr = pos_tab + (size_t)t * D;
    for (int c = threadIdx.x; c < D; c += 256) dst[c] = src[c] + pr[c];
    return;
  }
  const float fx = ((float)px + 0.5f) * ((float)PGRID / (float)gw) - 0.5f;
  const float fy = ((float)py + 0.5f) * ((float)PGRID / (float)gh) - 0.5f;
  const int ix = (int)floorf(fx), iy = (int)floorf(fy);
  const int x0 = max(0, min(ix, PGRID - 1)), x1 = max(0, min(ix + 1, PGRID - 1));
  const int y0 = max(0, min(iy, PGRID - 1)), y1 = max(0, min(iy + 1, PGRID - 1));
  const float dx = fx - (float)ix, dy = fy - (float)iy;
  const float w00 = (1.0f - dy) * (1.0f - dx), w01 = (1.0f - dy) * dx;
  const float w10 = dy * (1.0f - dx),          w11 = dy * dx;
  for (int c = threadIdx.x; c < D; c += 256) {
    const float pv = w00 * pos_tab[((size_t)y0 * PGRID + x0) * D + c]
                   + w01 * pos_tab[((size_t)y0 * PGRID + x1) * D + c]
                   + w10 * pos_tab[((size_t)y1 * PGRID + x0) * D + c]
                   + w11 * pos_tab[((size_t)y1 * PGRID + x1) * D + c];
    dst[c] = src[c] + pv;
  }
}

__global__ void __launch_bounds__(256) ln_f32_k(const float* x, const float* w, const float* b, float* y) {
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* xr = x + (size_t)r * D; float* yr = y + (size_t)r * D;
  float v[4], s = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; i++) { v[i] = xr[tid + i * 256]; s += v[i]; }
  s = warp_sum(s); __shared__ float sm[8]; if (lane == 0) sm[warp] = s; __syncthreads();
  const float mean = warp_sum(lane < 8 ? sm[lane] : 0.0f) * (1.0f / D);
  float vr = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; i++) { const float d = v[i] - mean; vr += d * d; }
  vr = warp_sum(vr); if (lane == 0) sm[warp] = vr; __syncthreads();
  const float rs = rsqrtf(warp_sum(lane < 8 ? sm[lane] : 0.0f) * (1.0f / D) + EPS);
#pragma unroll
  for (int i = 0; i < 4; i++) { const int c = tid + i * 256; yr[c] = (v[i] - mean) * rs * w[c] + b[c]; }
}

__global__ void __launch_bounds__(256) ln_bf16_k(const float* x, const float* w, const float* b, __nv_bfloat16* y) {
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* xr = x + (size_t)r * D; __nv_bfloat16* yr = y + (size_t)r * D;
  float v[4], s = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; i++) { v[i] = xr[tid + i * 256]; s += v[i]; }
  s = warp_sum(s); __shared__ float sm[8]; if (lane == 0) sm[warp] = s; __syncthreads();
  const float mean = warp_sum(lane < 8 ? sm[lane] : 0.0f) * (1.0f / D);
  float vr = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; i++) { const float d = v[i] - mean; vr += d * d; }
  vr = warp_sum(vr); if (lane == 0) sm[warp] = vr; __syncthreads();
  const float rs = rsqrtf(warp_sum(lane < 8 ? sm[lane] : 0.0f) * (1.0f / D) + EPS);
#pragma unroll
  for (int i = 0; i < 4; i++) { const int c = tid + i * 256; yr[c] = __float2bfloat16((v[i] - mean) * rs * w[c] + b[c]); }
}

// Adjacent-pair 2D RoPE: CLS (r==0) has (pos_w=0, pos_h=0); patch (r=1+py*gw+px) has (pos_w=px+1, pos_h=py+1).
// Head dim HD=64: pairs 0..15 (dims 0..31) use pos_w, pairs 16..31 (dims 32..63) use pos_h, inv_freq = 10000^(-(i%16)/16).
__global__ void __launch_bounds__(256) qkv_rope_k(const float* qkv, const float* b, float* Q, float* K, float* V, int n_pos, int gw) {
  const int r = blockIdx.x;
  const int pos_w = (r == 0) ? 0 : (((r - 1) % gw) + 1);
  const int pos_h = (r == 0) ? 0 : (((r - 1) / gw) + 1);
  const float* src = qkv + (size_t)r * (3 * D);
  for (int p = threadIdx.x; p < D / 2; p += 256) {
    const int d0 = 2 * p, d1 = d0 + 1;
    const int h = d0 / HD, pair = (d0 % HD) >> 1;
    const float pos = (pair < 16) ? (float)pos_w : (float)pos_h;
    const float ang = pos * powf(THETA, -(float)(pair & 15) * (1.0f / 16.0f));
    float sn, cs; __sincosf(ang, &sn, &cs);
    const size_t dst_off = ((size_t)h * n_pos + r) * HD + (d0 % HD);
    const float q0 = src[d0] + b[d0], q1 = src[d1] + b[d1];
    const float k0 = src[D + d0] + b[D + d0], k1 = src[D + d1] + b[D + d1];
    Q[dst_off]     = q0 * cs - q1 * sn; Q[dst_off + 1] = q0 * sn + q1 * cs;
    K[dst_off]     = k0 * cs - k1 * sn; K[dst_off + 1] = k0 * sn + k1 * cs;
    V[dst_off]     = src[2 * D + d0] + b[2 * D + d0];
    V[dst_off + 1] = src[2 * D + d1] + b[2 * D + d1];
  }
}

__global__ void __launch_bounds__(128) attn_k(const float* Q, const float* K, const float* V, __nv_bfloat16* O, int n_pos) {
  __shared__ float Ks[32][HD], Vs[32][HD];
  const int h = blockIdx.y, q = blockIdx.x * 128 + threadIdx.x;
  const bool valid = q < n_pos;
  const float sc = rsqrtf((float)HD);
  float qv[HD], acc[HD];
#pragma unroll
  for (int d = 0; d < HD; d++) { qv[d] = valid ? Q[((size_t)h * n_pos + q) * HD + d] * sc : 0.0f; acc[d] = 0.0f; }
  float m = -INFINITY, l = 0.0f;
  for (int k0 = 0; k0 < n_pos; k0 += 32) {
    __syncthreads();
    for (int i = threadIdx.x; i < 32 * HD; i += 128) {
      const int kk = k0 + (i >> 6), dd = i & 63;
      Ks[i >> 6][dd] = (kk < n_pos) ? K[((size_t)h * n_pos + kk) * HD + dd] : 0.0f;
      Vs[i >> 6][dd] = (kk < n_pos) ? V[((size_t)h * n_pos + kk) * HD + dd] : 0.0f;
    }
    __syncthreads();
    const int nk = min(32, n_pos - k0);
    float s[32], tm = -INFINITY;
    for (int j = 0; j < nk; j++) {
      float a = 0.0f;
#pragma unroll
      for (int d = 0; d < HD; d++) a = fmaf(qv[d], Ks[j][d], a);
      s[j] = a; tm = fmaxf(tm, a);
    }
    const float mn = fmaxf(m, tm), al = expf(m - mn);
    l *= al;
#pragma unroll
    for (int d = 0; d < HD; d++) acc[d] *= al;
    for (int j = 0; j < nk; j++) {
      const float p = expf(s[j] - mn);
      l += p;
#pragma unroll
      for (int d = 0; d < HD; d++) acc[d] = fmaf(p, Vs[j][d], acc[d]);
    }
    m = mn;
  }
  if (valid) {
    const float il = 1.0f / l;
#pragma unroll
    for (int d = 0; d < HD; d++) O[(size_t)q * D + h * HD + d] = __float2bfloat16(acc[d] * il);
  }
}

__global__ void __launch_bounds__(256) bias_ls_res_k(float* X, const float* T, const float* bias, const float* ls, int cols) {
  const size_t base = (size_t)blockIdx.x * cols;
  for (int c = threadIdx.x; c < cols; c += 256) {
    float v = T[base + c] + (bias ? bias[c] : 0.0f);
    if (ls) v *= ls[c];
    X[base + c] += v;
  }
}

__global__ void __launch_bounds__(256) bias_erf_gelu_bf_k(const float* T, const float* bias, __nv_bfloat16* out, int cols) {
  const size_t base = (size_t)blockIdx.x * cols;
  for (int c = threadIdx.x; c < cols; c += 256) {
    const float x = T[base + c] + (bias ? bias[c] : 0.0f);
    out[base + c] = __float2bfloat16(0.5f * x * (1.0f + erff(x * 0.70710678118654752440f)));
  }
}

__global__ void __launch_bounds__(256) bias_out_f32_k(const float* T, const float* bias, float* out, int cols) {
  const size_t base = (size_t)blockIdx.x * cols;
  for (int c = threadIdx.x; c < cols; c += 256) out[base + c] = T[base + c] + (bias ? bias[c] : 0.0f);
}

// Drop CLS (row 0) and merge 2x2 patches in (dy, dx) patch-major order into [merged, 4*D] bf16.
__global__ void __launch_bounds__(256) merge_2x2_k(const float* X, __nv_bfloat16* M, int gw) {
  const int m = blockIdx.x, mw = gw / MG, my = m / mw, mx = m % mw;
  __nv_bfloat16* dst = M + (size_t)m * MERGE_D;
  for (int i = threadIdx.x; i < MERGE_D; i += 256) {
    const int sub = i / D, c = i % D, dy = sub >> 1, dx = sub & 1;
    const int r = 1 + (2 * my + dy) * gw + (2 * mx + dx);
    dst[i] = __float2bfloat16(X[(size_t)r * D + c]);
  }
}
} // namespace vis_ink2

namespace vis {
struct Inkling2Tower : TowerBase {
  struct Blk {
    __nv_bfloat16 *qkv_w, *out_w, *up_w, *down_w;
    float *qkv_b, *out_b, *up_b, *down_b;
    float *ln1_w, *ln1_b, *ls1, *ln2_w, *ln2_b, *ls2;
  };
  __nv_bfloat16 *pe_w = nullptr, *mm1_w = nullptr, *mm2_w = nullptr;
  float *pos_tab = nullptr, *cls_vec = nullptr, *pre_w = nullptr, *pre_b = nullptr, *mm1_b = nullptr, *mm2_b = nullptr;
  std::vector<Blk> L;
  cublasHandle_t cb = nullptr;
  float *X = nullptr, *T = nullptr, *Q = nullptr, *K = nullptr, *V = nullptr;
  __nv_bfloat16 *Ah = nullptr, *Hh = nullptr, *Mb = nullptr;
  size_t cap_n = 0;

  void load(const char* path) {
    Gguf g = load_gguf(path);
    proj = (int)g.nval.at("clip.vision.projection_dim");
    factor = vis_ink2::PS * vis_ink2::MG; // 40
    pad_id = 200054;                      // Inkling <|image_pad|> / patch placeholder
    mrope = false;
    raw_u8 = true;
    CB(cublasCreate(&cb));

    pe_w = vis_ink2::up_bf16(g, "v.patch_embd.weight");
    pos_tab = vis_ink2::up_f32_opt(g, "v.position_embd.weight");
    {
      auto ce = vis_ink2::deq_f32(g, "v.class_embd");
      const char* cpn = g.tensors.count("v.class_position_embd.weight") ? "v.class_position_embd.weight" : "v.class_position_embd";
      auto cp = vis_ink2::deq_f32(g, cpn);
      for (size_t i = 0; i < ce.size(); i++) ce[i] += cp[i];
      cls_vec = (float*)dev_upload(ce.data(), ce.size() * 4);
    }
    pre_w = vis_ink2::up_f32_opt(g, "v.pre_ln.weight");
    pre_b = vis_ink2::up_f32_opt(g, "v.pre_ln.bias");
    const int nl = (int)g.nval.at("clip.vision.block_count");
    L.resize(nl);
    for (int l = 0; l < nl; l++) {
      auto nm = [&](const char* s) { return "v.blk." + std::to_string(l) + "." + s; };
      Blk& b = L[l];
      b.ln1_w = vis_ink2::up_f32_opt(g, nm("ln1.weight")); b.ln1_b = vis_ink2::up_f32_opt(g, nm("ln1.bias"));
      if (g.tensors.count(nm("attn_qkv.weight"))) {
        b.qkv_w = vis_ink2::up_bf16(g, nm("attn_qkv.weight"));
        b.qkv_b = vis_ink2::up_f32_opt(g, nm("attn_qkv.bias"));
      } else {
        auto qw = vis_ink2::deq_f32(g, nm("attn_q.weight"));
        auto kw = vis_ink2::deq_f32(g, nm("attn_k.weight"));
        auto vw = vis_ink2::deq_f32(g, nm("attn_v.weight"));
        std::vector<__nv_bfloat16> qkv_bf(qw.size() + kw.size() + vw.size());
        size_t o = 0;
        for (float v : qw) qkv_bf[o++] = __float2bfloat16(v);
        for (float v : kw) qkv_bf[o++] = __float2bfloat16(v);
        for (float v : vw) qkv_bf[o++] = __float2bfloat16(v);
        b.qkv_w = (__nv_bfloat16*)dev_upload(qkv_bf.data(), qkv_bf.size() * 2);
        if (g.tensors.count(nm("attn_q.bias"))) {
          auto qb = vis_ink2::deq_f32(g, nm("attn_q.bias"));
          auto kb = vis_ink2::deq_f32(g, nm("attn_k.bias"));
          auto vb = vis_ink2::deq_f32(g, nm("attn_v.bias"));
          std::vector<float> qkv_b; qkv_b.reserve(qb.size() + kb.size() + vb.size());
          qkv_b.insert(qkv_b.end(), qb.begin(), qb.end());
          qkv_b.insert(qkv_b.end(), kb.begin(), kb.end());
          qkv_b.insert(qkv_b.end(), vb.begin(), vb.end());
          b.qkv_b = (float*)dev_upload(qkv_b.data(), qkv_b.size() * 4);
        } else b.qkv_b = nullptr;
      }
      b.out_w = vis_ink2::up_bf16(g, nm("attn_out.weight")); b.out_b = vis_ink2::up_f32_opt(g, nm("attn_out.bias"));
      b.ls1   = vis_ink2::up_f32_opt(g, nm("ls1.weight"));
      b.ln2_w = vis_ink2::up_f32_opt(g, nm("ln2.weight")); b.ln2_b = vis_ink2::up_f32_opt(g, nm("ln2.bias"));
      b.up_w  = vis_ink2::up_bf16(g, nm("ffn_up.weight")); b.up_b  = vis_ink2::up_f32_opt(g, nm("ffn_up.bias"));
      b.down_w = vis_ink2::up_bf16(g, nm("ffn_down.weight")); b.down_b = vis_ink2::up_f32_opt(g, nm("ffn_down.bias"));
      b.ls2   = vis_ink2::up_f32_opt(g, nm("ls2.weight"));
    }
    mm1_w = vis_ink2::up_bf16(g, "mm.1.weight"); mm1_b = vis_ink2::up_f32_opt(g, "mm.1.bias");
    mm2_w = vis_ink2::up_bf16(g, "mm.2.weight"); mm2_b = vis_ink2::up_f32_opt(g, "mm.2.bias");
    munmap(g.base, g.size);
  }

  void reserve(size_t n_pos) {
    if (n_pos <= cap_n) return;
    if (cap_n) { cudaFree(X); cudaFree(T); cudaFree(Q); cudaFree(K); cudaFree(V); cudaFree(Ah); cudaFree(Hh); cudaFree(Mb); }
    cap_n = n_pos;
    CK(cudaMalloc(&X, n_pos * vis_ink2::D * 4));
    CK(cudaMalloc(&T, n_pos * (size_t)std::max(vis_ink2::FF, 3 * vis_ink2::D) * 4));
    CK(cudaMalloc(&Q, n_pos * vis_ink2::D * 4));
    CK(cudaMalloc(&K, n_pos * vis_ink2::D * 4));
    CK(cudaMalloc(&V, n_pos * vis_ink2::D * 4));
    CK(cudaMalloc(&Ah, n_pos * (size_t)std::max(vis_ink2::D, vis_ink2::PDIM) * 2));
    CK(cudaMalloc(&Hh, n_pos * (size_t)vis_ink2::FF * 2));
    CK(cudaMalloc(&Mb, (n_pos / 4 + 2) * (size_t)vis_ink2::MERGE_D * 2));
  }

  void gemm(const __nv_bfloat16* W, const __nv_bfloat16* A, float* Y, int N, int Kk, int R, cudaStream_t st) {
    const float one = 1.0f, zero = 0.0f;
    CB(cublasSetStream(cb, st));
    CB(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, R, Kk, &one, W, CUDA_R_16BF, Kk, A, CUDA_R_16BF, Kk, &zero, Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }

  int run_backbone(int gh, int gw, float* out, cudaStream_t st) {
    const int n_patches = gh * gw, n_pos = n_patches + 1, merged = (gh / vis_ink2::MG) * (gw / vis_ink2::MG);
    gemm(pe_w, Ah, T, vis_ink2::D, vis_ink2::PDIM, n_patches, st);
    vis_ink2::stem_cls_pos_k<<<n_pos, 256, 0, st>>>(X, T, pos_tab, cls_vec, gh, gw);
    if (pre_w) vis_ink2::ln_f32_k<<<n_pos, 256, 0, st>>>(X, pre_w, pre_b, X);

    for (size_t l = 0; l < L.size(); l++) {
      const Blk& b = L[l];
      vis_ink2::ln_bf16_k<<<n_pos, 256, 0, st>>>(X, b.ln1_w, b.ln1_b, Ah);
      gemm(b.qkv_w, Ah, T, 3 * vis_ink2::D, vis_ink2::D, n_pos, st);
      vis_ink2::qkv_rope_k<<<n_pos, 256, 0, st>>>(T, b.qkv_b, Q, K, V, n_pos, gw);
      vis_ink2::attn_k<<<dim3((n_pos + 127) / 128, vis_ink2::NH), 128, 0, st>>>(Q, K, V, Ah, n_pos);
      gemm(b.out_w, Ah, T, vis_ink2::D, vis_ink2::D, n_pos, st);
      vis_ink2::bias_ls_res_k<<<n_pos, 256, 0, st>>>(X, T, b.out_b, b.ls1, vis_ink2::D);

      vis_ink2::ln_bf16_k<<<n_pos, 256, 0, st>>>(X, b.ln2_w, b.ln2_b, Ah);
      gemm(b.up_w, Ah, T, vis_ink2::FF, vis_ink2::D, n_pos, st);
      vis_ink2::bias_erf_gelu_bf_k<<<n_pos, 256, 0, st>>>(T, b.up_b, Hh, vis_ink2::FF);
      gemm(b.down_w, Hh, T, vis_ink2::D, vis_ink2::FF, n_pos, st);
      vis_ink2::bias_ls_res_k<<<n_pos, 256, 0, st>>>(X, T, b.down_b, b.ls2, vis_ink2::D);
    }

    vis_ink2::merge_2x2_k<<<merged, 256, 0, st>>>(X, Mb, gw);
    gemm(mm1_w, Mb, T, vis_ink2::MERGE_D, vis_ink2::MERGE_D, merged, st);
    vis_ink2::bias_erf_gelu_bf_k<<<merged, 256, 0, st>>>(T, mm1_b, Hh, vis_ink2::MERGE_D);
    gemm(mm2_w, Hh, T, proj, vis_ink2::MERGE_D, merged, st);
    vis_ink2::bias_out_f32_k<<<merged, 256, 0, st>>>(T, mm2_b, out, proj);
    return merged;
  }

  int encode_u8(const uint8_t* pixd, int H, int W, int ch, int cw, int frames, int pool, float* out, cudaStream_t st) override {
    (void)frames; (void)pool;
    const int step = vis_ink2::PS * vis_ink2::MG;
    if (H % step || W % step) { fprintf(stderr, "inkling2v: H=%d W=%d must be multiples of %d\n", H, W, step); exit(1); }
    const int gh = H / vis_ink2::PS, gw = W / vis_ink2::PS;
    reserve((size_t)gh * gw + 1);
    vis_ink2::patchify_u8_k<<<gh * gw, 256, 0, st>>>(pixd, Ah, gh, gw, ch, cw);
    return run_backbone(gh, gw, out, st);
  }

  int encode_f32(const float* pixd, int H, int W, float* out, cudaStream_t st) override {
    const int step = vis_ink2::PS * vis_ink2::MG;
    if (H % step || W % step) { fprintf(stderr, "inkling2v: H=%d W=%d must be multiples of %d\n", H, W, step); exit(1); }
    const int gh = H / vis_ink2::PS, gw = W / vis_ink2::PS;
    reserve((size_t)gh * gw + 1);
    vis_ink2::patchify_f32_k<<<gh * gw, 256, 0, st>>>(pixd, Ah, H, W, gw);
    return run_backbone(gh, gw, out, st);
  }
};
} // namespace vis
