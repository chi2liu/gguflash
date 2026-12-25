#pragma once
// Muse-Glimmer-1.5 vision encoder (mmproj GGUF: projector_type == "muse-glimmer-1.5").
// 50 blocks, D=1536, FF=8960, NH=16, HD=96, patch=14, merge=2, window=32x32 (full attn on (l+1)%4==0 || l==NL-1),
// 1-indexed adjacent-pair 2D axial RoPE (col+1 on dims 0..47, row+1 on dims 48..95, theta=10000),
// zero-padded half-pixel bilinear 32x32 position table, exact-erf GELU, channel-major 2x2 merge, 3-layer MLP projector.
#include "model/vision/tower.cuh"
#include "model/vision/inkling2_tower.cuh"

namespace vis_muse {
static constexpr int D = 1536, FF = 8960, NH = 16, HD = 96, PS = 14, MG = 2, WIN = 32, PDIM = 1176, PROJ_H = 4096;
static constexpr float EPS = 1e-5f, THETA = 10000.0f;

static inline float bf16_to_f(uint16_t u) { uint32_t w = (uint32_t)u << 16; float f; memcpy(&f, &w, 4); return f; }
static inline __nv_bfloat16 f_to_bf16_h(float f) { return __float2bfloat16(f); }

static std::vector<float> deq_tensor_f32(const Gguf& g, const std::string& nm) {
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
  } else if (t.type == 8) {   // Q8_0: 32 elements per 34-byte block (fp16 d + int8[32])
    const size_t nb = n / 32;
#pragma omp parallel for
    for (size_t b = 0; b < nb; b++) {
      const uint8_t* bp = src + b * 34;
      half dh; memcpy(&dh, bp, 2); const float d = __half2float(dh);
      const int8_t* qs = (const int8_t*)(bp + 2);
      for (int j = 0; j < 32; j++) out[b * 32 + j] = d * (float)qs[j];
    }
  } else if (t.type == 3) {   // Q4_1: 32 elements per 20-byte block (fp16 d + fp16 m + uint8[16], split nibbles)
    const size_t nb = n / 32;
#pragma omp parallel for
    for (size_t b = 0; b < nb; b++) {
      const uint8_t* bp = src + b * 20;
      half dh, mh; memcpy(&dh, bp, 2); memcpy(&mh, bp + 2, 2);
      const float d = __half2float(dh), m = __half2float(mh);
      const uint8_t* qs = bp + 4;
      for (int j = 0; j < 16; j++) {
        out[b * 32 + j]      = d * (float)(qs[j] & 0x0F) + m;
        out[b * 32 + j + 16] = d * (float)(qs[j] >> 4)   + m;
      }
    }
  } else {
    fprintf(stderr, "muse vision: unsupported tensor type %d for %s\n", t.type, nm.c_str()); exit(1);
  }
  return out;
}

static float* up_f32_m(const Gguf& g, const std::string& nm) {
  auto v = deq_tensor_f32(g, nm);
  return (float*)dev_upload(v.data(), v.size() * 4);
}
static __nv_bfloat16* up_bf16_m(const Gguf& g, const std::string& nm) {
  auto v = deq_tensor_f32(g, nm);
  std::vector<__nv_bfloat16> b(v.size());
#pragma omp parallel for
  for (size_t i = 0; i < v.size(); i++) b[i] = f_to_bf16_h(v[i]);
  return (__nv_bfloat16*)dev_upload(b.data(), b.size() * 2);
}

__global__ void __launch_bounds__(256) patchify_k(const uint8_t* pix, __nv_bfloat16* out, const int2* coords, int gh, int gw, int frames) {
  const int t = blockIdx.x;
  const int2 pos = coords[t];
  const int W = gw * PS;
  const size_t fbytes = frames > 1 ? (size_t)(gh * PS) * W * 3 : 0;
  __nv_bfloat16* row = out + (size_t)t * PDIM;
  for (int f = threadIdx.x; f < PDIM; f += 256) {
    const int ch = f / (2 * PS * PS), fr = (f / (PS * PS)) & 1, w = f % (PS * PS);
    const int y = pos.x * PS + w / PS, x = pos.y * PS + w % PS;
    const uint8_t b = pix[fr * fbytes + ((size_t)y * W + x) * 3 + ch];
    row[f] = __float2bfloat16((float)b * (1.0f / 127.5f) - 1.0f);
  }
}

__device__ __forceinline__ void bilinear_taps(int idx, int sz, int tap[2], float wt[2]) {
  const float src = ((float)idx + 0.5f) * ((float)WIN / (float)sz) - 0.5f;
  const float lo = floorf(src);
  for (int o = 0; o < 2; o++) {
    const float p = lo + (float)o;
    const bool in = (p >= 0.0f && p <= (float)(WIN - 1));
    const float cp = fminf(fmaxf(p, 0.0f), (float)(WIN - 1));
    tap[o] = (int)cp;
    wt[o] = in ? (1.0f - fabsf(src - p)) : 0.0f;
  }
}

__global__ void __launch_bounds__(256) pos_add_k(float* X, const float* T, const __nv_bfloat16* pos_tab, const int2* coords, int gh, int gw) {
  const int t = blockIdx.x;
  const int2 pos = coords[t];
  int rt[2], ct[2]; float rw[2], cw[2];
  bilinear_taps(pos.x, gh, rt, rw);
  bilinear_taps(pos.y, gw, ct, cw);
  for (int c = threadIdx.x; c < D; c += 256) {
    float pv = 0.0f;
    for (int h = 0; h < 2; h++)
      for (int w = 0; w < 2; w++)
        pv += rw[h] * cw[w] * __bfloat162float(pos_tab[((size_t)rt[h] * WIN + ct[w]) * D + c]);
    X[(size_t)t * D + c] = T[(size_t)t * D + c] + pv;
  }
}

__global__ void __launch_bounds__(256) ln_f32_k(const float* x, const float* w, const float* b, float* y) {
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* xr = x + (size_t)r * D; float* yr = y + (size_t)r * D;
  float v[6], s = 0.0f;
#pragma unroll
  for (int i = 0; i < 6; i++) { v[i] = xr[tid + i * 256]; s += v[i]; }
  s = warp_sum(s); __shared__ float sm[8]; if (lane == 0) sm[warp] = s; __syncthreads();
  const float mean = warp_sum(lane < 8 ? sm[lane] : 0.0f) / D;
  float vr = 0.0f;
#pragma unroll
  for (int i = 0; i < 6; i++) { float d = v[i] - mean; vr += d * d; }
  vr = warp_sum(vr); if (lane == 0) sm[warp] = vr; __syncthreads();
  const float rs = rsqrtf(warp_sum(lane < 8 ? sm[lane] : 0.0f) / D + EPS);
#pragma unroll
  for (int i = 0; i < 6; i++) { int c = tid + i * 256; yr[c] = (v[i] - mean) * rs * w[c] + b[c]; }
}

__global__ void __launch_bounds__(256) ln_bf16_k(const float* x, const float* w, const float* b, __nv_bfloat16* y) {
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* xr = x + (size_t)r * D; __nv_bfloat16* yr = y + (size_t)r * D;
  float v[6], s = 0.0f;
#pragma unroll
  for (int i = 0; i < 6; i++) { v[i] = xr[tid + i * 256]; s += v[i]; }
  s = warp_sum(s); __shared__ float sm[8]; if (lane == 0) sm[warp] = s; __syncthreads();
  const float mean = warp_sum(lane < 8 ? sm[lane] : 0.0f) / D;
  float vr = 0.0f;
#pragma unroll
  for (int i = 0; i < 6; i++) { float d = v[i] - mean; vr += d * d; }
  vr = warp_sum(vr); if (lane == 0) sm[warp] = vr; __syncthreads();
  const float rs = rsqrtf(warp_sum(lane < 8 ? sm[lane] : 0.0f) / D + EPS);
#pragma unroll
  for (int i = 0; i < 6; i++) { int c = tid + i * 256; yr[c] = __float2bfloat16((v[i] - mean) * rs * w[c] + b[c]); }
}

__global__ void __launch_bounds__(256) qkv_rope_k(const float* qkv, const float* qb, const float* kb, const float* vb,
                                                   float* Q, float* K, float* V, const int2* coords, int n) {
  const int t = blockIdx.x;
  const int2 pos = coords[t];
  const float* src = qkv + (size_t)t * (3 * D);
  for (int p = threadIdx.x; p < D / 2; p += 256) {
    const int idx0 = 2 * p, idx1 = idx0 + 1;
    const int hd0 = idx0 % HD;
    const int sub_pair = (hd0 % (HD / 2)) / 2;
    const int axis = (hd0 < (HD / 2) ? pos.y : pos.x) + 1;
    const float ang = (float)axis * powf(THETA, -2.0f * (float)sub_pair / (float)(HD / 2));
    float sn, cs; sincosf(ang, &sn, &cs);

    const float q0 = __bfloat162float(__float2bfloat16(src[idx0] + qb[idx0]));
    const float q1 = __bfloat162float(__float2bfloat16(src[idx1] + qb[idx1]));
    Q[(size_t)t * D + idx0] = __bfloat162float(__float2bfloat16(q0 * cs - q1 * sn));
    Q[(size_t)t * D + idx1] = __bfloat162float(__float2bfloat16(q1 * cs + q0 * sn));

    const float k0 = __bfloat162float(__float2bfloat16(src[D + idx0] + kb[idx0]));
    const float k1 = __bfloat162float(__float2bfloat16(src[D + idx1] + kb[idx1]));
    K[(size_t)t * D + idx0] = __bfloat162float(__float2bfloat16(k0 * cs - k1 * sn));
    K[(size_t)t * D + idx1] = __bfloat162float(__float2bfloat16(k1 * cs + k0 * sn));

    V[(size_t)t * D + idx0] = __bfloat162float(__float2bfloat16(src[2 * D + idx0] + vb[idx0]));
    V[(size_t)t * D + idx1] = __bfloat162float(__float2bfloat16(src[2 * D + idx1] + vb[idx1]));
  }
  (void)n;
}

__global__ void __launch_bounds__(64) attn_k(const float* Q, const float* K, const float* V, __nv_bfloat16* O,
                                              const int2* win_bounds, int n, bool whole) {
  const int qi = blockIdx.x * 64 + threadIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const int2 wb = (qi < n && !whole) ? win_bounds[qi] : make_int2(0, n);
  __shared__ int s_lo, s_hi;
  if (tid == 0) { s_lo = n; s_hi = 0; }
  __syncthreads();
  if (qi < n) { atomicMin(&s_lo, wb.x); atomicMax(&s_hi, wb.y); }
  __syncthreads();
  const int cta_lo = s_lo, cta_hi = s_hi;

  float qv[HD], acc[HD];
  const float scale = rsqrtf((float)HD);
  if (qi < n) {
    const float* qr = Q + (size_t)qi * D + h * HD;
#pragma unroll
    for (int d = 0; d < HD; d++) { qv[d] = qr[d] * scale; acc[d] = 0.0f; }
  }
  float m = -INFINITY, l = 0.0f;
  __shared__ float Ks[32][HD + 4], Vs[32][HD + 4];
  for (int t0 = cta_lo; t0 < cta_hi; t0 += 32) {
    const int nk = min(32, cta_hi - t0);
    for (int idx = tid; idx < nk * HD; idx += 64) {
      const int kr = idx / HD, kd = idx % HD;
      Ks[kr][kd] = K[(size_t)(t0 + kr) * D + h * HD + kd];
      Vs[kr][kd] = V[(size_t)(t0 + kr) * D + h * HD + kd];
    }
    __syncthreads();
    if (qi < n) {
      for (int k = 0; k < nk; k++) {
        const int gk = t0 + k;
        if (gk < wb.x || gk >= wb.y) continue;
        float sc = 0.0f;
#pragma unroll
        for (int d = 0; d < HD; d++) sc += qv[d] * Ks[k][d];
        const float mn = fmaxf(m, sc);
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p = __expf(sc - mn);
        l = l * alpha + p; m = mn;
#pragma unroll
        for (int d = 0; d < HD; d++) acc[d] = acc[d] * alpha + p * Vs[k][d];
      }
    }
    __syncthreads();
  }
  if (qi < n) {
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    __nv_bfloat16* dst = O + (size_t)qi * D + h * HD;
#pragma unroll
    for (int d = 0; d < HD; d++) dst[d] = __float2bfloat16(acc[d] * inv);
  }
}

__global__ void __launch_bounds__(256) bias_res_k(float* X, const float* T, const float* b, int W) {
  const int r = blockIdx.x;
  for (int c = threadIdx.x; c < W; c += 256) X[(size_t)r * W + c] += T[(size_t)r * W + c] + b[c];
}

__global__ void __launch_bounds__(256) bias_erf_gelu_bf_k(const float* T, const float* b, __nv_bfloat16* H, int W) {
  const int r = blockIdx.x;
  for (int c = threadIdx.x; c < W; c += 256) {
    const float x = T[(size_t)r * W + c] + (b ? b[c] : 0.0f);
    const float g = 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
    H[(size_t)r * W + c] = __float2bfloat16(g);
  }
}

__global__ void __launch_bounds__(256) merge_k(const __nv_bfloat16* norm_in, __nv_bfloat16* merged_out, const int* rc2tok, int gh, int gw, int pool) {
  const int unit = blockIdx.x;
  const int uw = gw / (MG * pool);
  const int top = (unit / uw) * MG, left = (unit % uw) * MG;
  const float sc = 1.0f / (float)(pool * pool);
  __nv_bfloat16* out = merged_out + (size_t)unit * (MG * MG * D);
  for (int s = 0; s < MG * MG; s++) {
    const int cr = (top + s / MG) * pool, cc = (left + s % MG) * pool;
    for (int ch = threadIdx.x; ch < D; ch += 256) {
      float sum = 0.0f;
      for (int dy = 0; dy < pool; dy++)
        for (int dx = 0; dx < pool; dx++) {
          const int tok = rc2tok[(cr + dy) * gw + (cc + dx)];
          sum += __bfloat162float(norm_in[(size_t)tok * D + ch]);
        }
      out[ch * (MG * MG) + s] = __float2bfloat16(sum * sc);
    }
  }
}
} // namespace vis_muse

namespace vis {
struct MuseTower : TowerBase {
  int nl = 50;
  cublasHandle_t cb = nullptr;
  __nv_bfloat16 *pe_w = nullptr, *pos_tab = nullptr, *mm0_w = nullptr, *mm1_w = nullptr, *mm2_w = nullptr;
  float *pre_w = nullptr, *pre_b = nullptr, *post_w = nullptr, *post_b = nullptr;
  struct Blk {
    __nv_bfloat16 *qkv_w, *out_w, *up_w, *down_w;
    float *q_b, *k_b, *v_b, *out_b, *up_b, *down_b, *ln1_w, *ln1_b, *ln2_w, *ln2_b;
  };
  std::vector<Blk> L;
  size_t cap_n = 0;
  float *X = nullptr, *T = nullptr, *Q = nullptr, *K = nullptr, *V = nullptr;
  __nv_bfloat16 *Ah = nullptr, *Hh = nullptr, *Mb = nullptr;
  int2 *coords_d = nullptr, *wb_d = nullptr; int* rc2tok_d = nullptr;

  void load(const char* path) {
    factor = 28; pad_id = 200092; mrope = false; raw_u8 = true;
    Gguf g = load_gguf(path);
    std::string pt = g.sval.count("clip.vision.projector_type") ? g.sval.at("clip.vision.projector_type")
                   : (g.sval.count("clip.projector_type") ? g.sval.at("clip.projector_type") : "");
    if (pt != "muse-glimmer-1.5") {
      fprintf(stderr, "muse vision: expected projector_type muse-glimmer-1.5, got '%s'\n", pt.c_str()); exit(1);
    }
    nl = (int)g.nval.at("clip.vision.block_count");
    proj = (int)g.nval.at("clip.vision.projection_dim");
    CB(cublasCreate(&cb));

    {
      auto w0 = vis_muse::deq_tensor_f32(g, "v.patch_embd.weight");
      auto w1 = vis_muse::deq_tensor_f32(g, "v.patch_embd.weight.1");
      std::vector<__nv_bfloat16> pw((size_t)vis_muse::D * vis_muse::PDIM);
      for (int o = 0; o < vis_muse::D; o++) {
        for (int ch = 0; ch < 3; ch++) {
          for (int w = 0; w < 196; w++) {
            pw[(size_t)o * vis_muse::PDIM + (ch * 2 + 0) * 196 + w] = __float2bfloat16(w0[(size_t)o * 588 + ch * 196 + w]);
            pw[(size_t)o * vis_muse::PDIM + (ch * 2 + 1) * 196 + w] = __float2bfloat16(w1[(size_t)o * 588 + ch * 196 + w]);
          }
        }
      }
      pe_w = (__nv_bfloat16*)dev_upload(pw.data(), pw.size() * 2);
    }
    pos_tab = vis_muse::up_bf16_m(g, "v.position_embd.weight");
    pre_w = vis_muse::up_f32_m(g, "v.pre_ln.weight"); pre_b = vis_muse::up_f32_m(g, "v.pre_ln.bias");
    for (int l = 0; l < nl; l++) {
      auto nm = [&](const char* s) { return "v.blk." + std::to_string(l) + "." + s; };
      Blk b;
      auto qw = vis_muse::deq_tensor_f32(g, nm("attn_q.weight"));
      auto kw = vis_muse::deq_tensor_f32(g, nm("attn_k.weight"));
      auto vw = vis_muse::deq_tensor_f32(g, nm("attn_v.weight"));
      std::vector<__nv_bfloat16> qkv(qw.size() + kw.size() + vw.size());
#pragma omp parallel for
      for (size_t i = 0; i < qw.size(); i++) {
        qkv[i] = __float2bfloat16(qw[i]);
        qkv[qw.size() + i] = __float2bfloat16(kw[i]);
        qkv[2 * qw.size() + i] = __float2bfloat16(vw[i]);
      }
      b.qkv_w = (__nv_bfloat16*)dev_upload(qkv.data(), qkv.size() * 2);
      b.q_b = vis_muse::up_f32_m(g, nm("attn_q.bias"));
      b.k_b = vis_muse::up_f32_m(g, nm("attn_k.bias"));
      b.v_b = vis_muse::up_f32_m(g, nm("attn_v.bias"));
      b.out_w = vis_muse::up_bf16_m(g, nm("attn_out.weight"));
      b.out_b = vis_muse::up_f32_m(g, nm("attn_out.bias"));
      b.up_w = vis_muse::up_bf16_m(g, nm("ffn_up.weight"));
      b.up_b = vis_muse::up_f32_m(g, nm("ffn_up.bias"));
      b.down_w = vis_muse::up_bf16_m(g, nm("ffn_down.weight"));
      b.down_b = vis_muse::up_f32_m(g, nm("ffn_down.bias"));
      b.ln1_w = vis_muse::up_f32_m(g, nm("ln1.weight")); b.ln1_b = vis_muse::up_f32_m(g, nm("ln1.bias"));
      b.ln2_w = vis_muse::up_f32_m(g, nm("ln2.weight")); b.ln2_b = vis_muse::up_f32_m(g, nm("ln2.bias"));
      L.push_back(b);
    }
    post_w = vis_muse::up_f32_m(g, "v.post_ln.weight"); post_b = vis_muse::up_f32_m(g, "v.post_ln.bias");
    mm0_w = vis_muse::up_bf16_m(g, "mm.0.weight");
    mm1_w = vis_muse::up_bf16_m(g, "mm.1.weight");
    mm2_w = vis_muse::up_bf16_m(g, "mm.2.weight");
    munmap(g.base, g.size);
  }

  void reserve(size_t n) {
    if (n <= cap_n) return;
    if (cap_n) { cudaFree(X); cudaFree(T); cudaFree(Q); cudaFree(K); cudaFree(V); cudaFree(Ah); cudaFree(Hh); cudaFree(Mb); cudaFree(coords_d); cudaFree(wb_d); cudaFree(rc2tok_d); }
    cap_n = n;
    CK(cudaMalloc(&X, n * vis_muse::D * 4));
    CK(cudaMalloc(&T, n * (size_t)std::max(vis_muse::FF, 3 * vis_muse::D) * 4));
    CK(cudaMalloc(&Q, n * vis_muse::D * 4));
    CK(cudaMalloc(&K, n * vis_muse::D * 4));
    CK(cudaMalloc(&V, n * vis_muse::D * 4));
    CK(cudaMalloc(&Ah, n * (size_t)std::max(vis_muse::D, vis_muse::PDIM) * 2));
    CK(cudaMalloc(&Hh, n * (size_t)vis_muse::FF * 2));
    CK(cudaMalloc(&Mb, (n / 4 + 1) * (size_t)(4 * vis_muse::D) * 2));
    CK(cudaMalloc(&coords_d, n * sizeof(int2)));
    CK(cudaMalloc(&wb_d, n * sizeof(int2)));
    CK(cudaMalloc(&rc2tok_d, n * sizeof(int)));
  }

  void gemm(const __nv_bfloat16* W, const __nv_bfloat16* A, float* Y, int N, int Kk, int R, cudaStream_t st) {
    const float one = 1.0f, zero = 0.0f;
    CB(cublasSetStream(cb, st));
    CB(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, R, Kk, &one, W, CUDA_R_16BF, Kk, A, CUDA_R_16BF, Kk, &zero, Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }

  int encode_u8(const uint8_t* pixd, int H, int W, int ch, int cw, int frames, int pool, float* out, cudaStream_t st) override {
    (void)ch; (void)cw;
    const int step = vis_muse::PS * vis_muse::MG * pool;
    if (H % step || W % step) { fprintf(stderr, "muse vision: H=%d W=%d not multiples of %d\n", H, W, step); exit(1); }
    const int gh = H / vis_muse::PS, gw = W / vis_muse::PS, n = gh * gw;
    const int merged = (gh / (vis_muse::MG * pool)) * (gw / (vis_muse::MG * pool));
    reserve(n);

    std::vector<int2> coords(n), wb(n);
    std::vector<int> rc2tok(n);
    int idx = 0;
    for (int top = 0; top < gh; top += vis_muse::WIN) {
      for (int left = 0; left < gw; left += vis_muse::WIN) {
        const int w0 = idx;
        const int r1 = std::min(gh, top + vis_muse::WIN), c1 = std::min(gw, left + vis_muse::WIN);
        const int w1 = w0 + (r1 - top) * (c1 - left);
        for (int r = top; r < r1; r++) {
          for (int c = left; c < c1; c++) {
            coords[idx] = make_int2(r, c);
            wb[idx] = make_int2(w0, w1);
            rc2tok[r * gw + c] = idx;
            idx++;
          }
        }
      }
    }
    CK(cudaMemcpyAsync(coords_d, coords.data(), n * sizeof(int2), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(wb_d, wb.data(), n * sizeof(int2), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(rc2tok_d, rc2tok.data(), n * sizeof(int), cudaMemcpyHostToDevice, st));

    vis_muse::patchify_k<<<n, 256, 0, st>>>(pixd, Ah, coords_d, gh, gw, frames);
    gemm(pe_w, Ah, T, vis_muse::D, vis_muse::PDIM, n, st);
    vis_muse::pos_add_k<<<n, 256, 0, st>>>(X, T, pos_tab, coords_d, gh, gw);
    vis_muse::ln_f32_k<<<n, 256, 0, st>>>(X, pre_w, pre_b, X);

    for (int l = 0; l < nl; l++) {
      const Blk& b = L[l];
      const bool whole = ((l + 1) % 4 == 0) || (l == nl - 1);
      vis_muse::ln_bf16_k<<<n, 256, 0, st>>>(X, b.ln1_w, b.ln1_b, Ah);
      gemm(b.qkv_w, Ah, T, 3 * vis_muse::D, vis_muse::D, n, st);
      vis_muse::qkv_rope_k<<<n, 256, 0, st>>>(T, b.q_b, b.k_b, b.v_b, Q, K, V, coords_d, n);
      vis_muse::attn_k<<<dim3((n + 63) / 64, vis_muse::NH), 64, 0, st>>>(Q, K, V, Ah, wb_d, n, whole);
      gemm(b.out_w, Ah, T, vis_muse::D, vis_muse::D, n, st);
      vis_muse::bias_res_k<<<n, 256, 0, st>>>(X, T, b.out_b, vis_muse::D);

      vis_muse::ln_bf16_k<<<n, 256, 0, st>>>(X, b.ln2_w, b.ln2_b, Ah);
      gemm(b.up_w, Ah, T, vis_muse::FF, vis_muse::D, n, st);
      vis_muse::bias_erf_gelu_bf_k<<<n, 256, 0, st>>>(T, b.up_b, Hh, vis_muse::FF);
      gemm(b.down_w, Hh, T, vis_muse::D, vis_muse::FF, n, st);
      vis_muse::bias_res_k<<<n, 256, 0, st>>>(X, T, b.down_b, vis_muse::D);
    }

    vis_muse::ln_bf16_k<<<n, 256, 0, st>>>(X, post_w, post_b, Ah);
    vis_muse::merge_k<<<merged, 256, 0, st>>>(Ah, Mb, rc2tok_d, gh, gw, pool);
    gemm(mm0_w, Mb, T, vis_muse::PROJ_H, 4 * vis_muse::D, merged, st);
    vis_muse::bias_erf_gelu_bf_k<<<merged, 256, 0, st>>>(T, nullptr, Hh, vis_muse::PROJ_H);
    gemm(mm1_w, Hh, T, vis_muse::PROJ_H, vis_muse::PROJ_H, merged, st);
    vis_muse::bias_erf_gelu_bf_k<<<merged, 256, 0, st>>>(T, nullptr, Hh, vis_muse::PROJ_H);
    gemm(mm2_w, Hh, out, proj, vis_muse::PROJ_H, merged, st);
    return merged;
  }
};

static inline TowerBase* load_any_tower(const char* path) {
  Gguf g = load_gguf(path);
  std::string pt = g.sval.count("clip.vision.projector_type") ? g.sval.at("clip.vision.projector_type")
                 : (g.sval.count("clip.projector_type") ? g.sval.at("clip.projector_type") : "");
  munmap(g.base, g.size);
  if (pt == "muse-glimmer-1.5") { auto* t = new MuseTower(); t->load(path); return t; }
  if (pt == "inkling2v") { auto* t = new Inkling2Tower(); t->load(path); return t; }
  auto* t = new Tower(); t->load(path); return t;
}
} // namespace vis
