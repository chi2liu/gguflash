#pragma once
// Vision tower of the Qwen3-VL style projectors (GGUF projector type qwen3vl_merger), used by the qwen35 and qwen35moe families for image input.
// Weights come from the F16 mmproj GGUF that accompanies the text model. The math follows the published graph of this projector:
//   pixels (float [3,H,W], x/127.5-1) -> two summed 16x16 convolutions (im2col + GEMM) in merge-window token order -> +bias +bilinear 48x48 position table
//   -> 27 pre-LN blocks (qkv+bias, 2D rotary, full attention, out-projection, tanh-GELU FFN) -> post LN -> 2x2 merge MLP -> [n/4, projection_dim] float32.
// Attention is fp32 on CUDA cores (one thread per query, online softmax), GEMMs are cuBLAS fp16 with fp32 accumulation.
namespace vis {
struct TowerBase {
  int proj = 0, factor = 32, pad_id = 248056;
  bool mrope = true, raw_u8 = false;
  virtual ~TowerBase() = default;
  virtual int encode_f32(const float* pixd, int H, int W, float* out, cudaStream_t st) { (void)pixd; (void)H; (void)W; (void)out; (void)st; return 0; }
  virtual int encode_u8(const uint8_t* pixd, int H, int W, int ch, int cw, int frames, int pool, float* out, cudaStream_t st) { (void)pixd; (void)H; (void)W; (void)ch; (void)cw; (void)frames; (void)pool; (void)out; (void)st; return 0; }
};
static constexpr int D = 1152, NH = 16, HD = 72, FF = 4304, NL = 27, PS = 16, MG = 2, PT = 48;   // width, heads, head dim, ffn, layers, patch, merge, table side

// one block per token: A[t, k] (k = ch*256 + ky*16 + kx) in merge-window token order
__global__ void im2col(const float* pix, half* A, int H, int W, int mx) {
  const int t = blockIdx.x, win = t >> 2, dy = (t >> 1) & 1, dx = t & 1;
  const int wy = win / mx, wx = win % mx, py = 2 * wy + dy, px = 2 * wx + dx;
  for (int k = threadIdx.x; k < 3 * 256; k += blockDim.x) {
    const int ch = k >> 8, r = k & 255, ky = r >> 4, kx = r & 15;
    A[(size_t)t * 768 + k] = __float2half(pix[((size_t)ch * H + py * PS + ky) * W + px * PS + kx]);
  }
}
// X[t, c] = acc[t, c] + patch_bias[c] + bilinear(pos_table)[py, px, c]   (align_corners resize 48x48 -> gy x gx)
__global__ void patch_finish(float* X, const float* acc, const float* bias, const float* pos, int gy, int gx, int mx) {
  const int t = blockIdx.x, win = t >> 2, dy = (t >> 1) & 1, dx = t & 1;
  const int wy = win / mx, wx = win % mx, py = 2 * wy + dy, px = 2 * wx + dx;
  const float fy = gy > 1 ? py * (float)(PT - 1) / (float)(gy - 1) : 0.f, fx = gx > 1 ? px * (float)(PT - 1) / (float)(gx - 1) : 0.f;
  const int y0 = min((int)floorf(fy), PT - 1), x0 = min((int)floorf(fx), PT - 1), y1 = min(y0 + 1, PT - 1), x1 = min(x0 + 1, PT - 1);
  const float ay = fy - y0, ax = fx - x0;
  for (int c = threadIdx.x; c < D; c += blockDim.x) {
    const float p00 = pos[(size_t)(y0 * PT + x0) * D + c], p01 = pos[(size_t)(y0 * PT + x1) * D + c], p10 = pos[(size_t)(y1 * PT + x0) * D + c], p11 = pos[(size_t)(y1 * PT + x1) * D + c];
    const float pv = (1.f - ay) * ((1.f - ax) * p00 + ax * p01) + ay * ((1.f - ax) * p10 + ax * p11);
    X[(size_t)t * D + c] = acc[(size_t)t * D + c] + bias[c] + pv;
  }
}
// LayerNorm over D=1152 (128 threads x 9), eps 1e-6, output fp16
__global__ void ln_h(const float* X, const float* w, const float* b, half* out) {
  const int t = blockIdx.x, tid = threadIdx.x; float v[9], s = 0.f;
  for (int i = 0; i < 9; i++) { v[i] = X[(size_t)t * D + tid + i * 128]; s += v[i]; }
  __shared__ float red[4]; s = warp_sum(s); if ((tid & 31) == 0) red[tid >> 5] = s; __syncthreads();
  const float mean = (red[0] + red[1] + red[2] + red[3]) / D; __syncthreads();
  float q = 0.f; for (int i = 0; i < 9; i++) { const float d = v[i] - mean; q += d * d; }
  q = warp_sum(q); if ((tid & 31) == 0) red[tid >> 5] = q; __syncthreads();
  const float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) / D + 1e-6f);
  for (int i = 0; i < 9; i++) { const int c = tid + i * 128; out[(size_t)t * D + c] = __float2half((v[i] - mean) * rs * w[c] + b[c]); }
}
// qkv (fp32 [n, 3456], bias not yet added) -> Q,K,V fp32 [16, n, 72] with bias, 2D rotary on q and k (pairs j, j+36; j<18 -> y, else x)
__global__ void qkv_rope(const float* G, const float* bias, float* Q, float* K, float* V, int n, int mx) {
  const int t = blockIdx.x, win = t >> 2, dy = (t >> 1) & 1, dx = t & 1;
  const int wy = win / mx, wx = win % mx, py = 2 * wy + dy, px = 2 * wx + dx;
  for (int idx = threadIdx.x; idx < NH * 36; idx += blockDim.x) {
    const int h = idx / 36, j = idx % 36;
    const float ang = (j < 18 ? (float)py : (float)px) * powf(10000.f, -(float)(j % 18) / 18.f);
    const float cs = cosf(ang), sn = sinf(ang);
    const size_t o = ((size_t)h * n + t) * HD;
    for (int which = 0; which < 2; which++) {
      const int base = which * D + h * HD;
      const float x1 = G[(size_t)t * 3 * D + base + j] + bias[base + j], x2 = G[(size_t)t * 3 * D + base + j + 36] + bias[base + j + 36];
      float* dst = which == 0 ? Q : K;
      dst[o + j] = x1 * cs - x2 * sn; dst[o + j + 36] = x2 * cs + x1 * sn;
    }
  }
  for (int idx = threadIdx.x; idx < NH * HD; idx += blockDim.x) {
    const int h = idx / HD, d = idx % HD;
    V[((size_t)h * n + t) * HD + d] = G[(size_t)t * 3 * D + 2 * D + h * HD + d] + bias[2 * D + h * HD + d];
  }
}
// full (non-causal) attention, one thread per query, online softmax over key tiles of 32. grid (ceil(n/128), 16), block 128. out fp16 [n, 1152] (head-major columns)
__global__ void __launch_bounds__(128) attn(const float* Q, const float* K, const float* V, half* O, int n) {
  __shared__ float Ks[32][HD], Vs[32][HD];
  const int h = blockIdx.y, q = blockIdx.x * 128 + threadIdx.x; const bool valid = q < n;
  float qv[HD], o[HD]; const float sc = rsqrtf((float)HD);
  for (int d = 0; d < HD; d++) { qv[d] = valid ? Q[((size_t)h * n + q) * HD + d] * sc : 0.f; o[d] = 0.f; }
  float m = -INFINITY, l = 0.f;
  for (int k0 = 0; k0 < n; k0 += 32) {
    __syncthreads();
    for (int i = threadIdx.x; i < 32 * HD; i += 128) { const int kk = k0 + i / HD; Ks[i / HD][i % HD] = kk < n ? K[((size_t)h * n + kk) * HD + i % HD] : 0.f; Vs[i / HD][i % HD] = kk < n ? V[((size_t)h * n + kk) * HD + i % HD] : 0.f; }
    __syncthreads();
    const int nk = min(32, n - k0); float s[32]; float tm = -INFINITY;
    for (int j = 0; j < nk; j++) { float a = 0.f; for (int d = 0; d < HD; d++) a = fmaf(qv[d], Ks[j][d], a); s[j] = a; tm = fmaxf(tm, a); }
    const float mn = fmaxf(m, tm), al = expf(m - mn); l *= al; for (int d = 0; d < HD; d++) o[d] *= al;
    for (int j = 0; j < nk; j++) { const float p = expf(s[j] - mn); l += p; for (int d = 0; d < HD; d++) o[d] = fmaf(p, Vs[j][d], o[d]); }
    m = mn;
  }
  if (valid) { const float il = 1.f / l; for (int d = 0; d < HD; d++) O[(size_t)q * D + h * HD + d] = __float2half(o[d] * il); }
}
__global__ void bias_res(float* X, const float* T, const float* bias, int cols) {   // X += T + bias
  const size_t i = (size_t)blockIdx.x * cols; for (int c = threadIdx.x; c < cols; c += blockDim.x) X[i + c] += T[i + c] + bias[c];
}
__device__ __forceinline__ float gelu_t(float x) { return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))); }
__global__ void bias_gelu_h(const float* T, const float* bias, half* out, int cols) {
  const size_t i = (size_t)blockIdx.x * cols; for (int c = threadIdx.x; c < cols; c += blockDim.x) out[i + c] = __float2half(gelu_t(T[i + c] + bias[c]));
}
__global__ void bias_out(const float* T, const float* bias, float* out, int cols) {
  const size_t i = (size_t)blockIdx.x * cols; for (int c = threadIdx.x; c < cols; c += blockDim.x) out[i + c] = T[i + c] + bias[c];
}

struct Blk { half *qkv_w, *out_w, *up_w, *down_w; float *qkv_b, *out_b, *up_b, *down_b, *ln1_w, *ln1_b, *ln2_w, *ln2_b; };
struct Tower : TowerBase {
  std::vector<Blk> L; half *pe_w = nullptr, *mm0_w = nullptr, *mm2_w = nullptr; float *pe_b = nullptr, *pos = nullptr, *post_w = nullptr, *post_b = nullptr, *mm0_b = nullptr, *mm2_b = nullptr;
  cublasHandle_t cb = nullptr;
  // scratch (sized for the largest image seen)
  size_t cap_n = 0; float *X = nullptr, *T = nullptr, *Q = nullptr, *K = nullptr, *V = nullptr; half *Hh = nullptr, *Ah = nullptr; float* pix = nullptr; size_t cap_pix = 0;

  static float rd_elem(const Tensor& t, const uint8_t* raw, size_t i) {
    if (t.type == 0) return ((const float*)raw)[i];
    if (t.type == 1) return f16_to_f32(((const uint16_t*)raw)[i]);
    if (t.type == 30) return gguf_bf16_to_f32(((const uint16_t*)raw)[i]);
    fprintf(stderr, "vision: unsupported tensor type %d\n", t.type); exit(1);
  }
  static half* up_half(const Gguf& g, const std::string& name, size_t* n_out = nullptr) {
    const Tensor& t = g.tensors.at(name); size_t n = 1; for (auto d : t.dims) n *= d; if (n_out) *n_out = n;
    const uint8_t* raw = g.tdata(t);
    if (t.type == 1) return (half*)dev_upload(raw, n * 2);
    std::vector<uint16_t> h(n); for (size_t i = 0; i < n; i++) h[i] = f32_to_f16(rd_elem(t, raw, i));
    return (half*)dev_upload(h.data(), n * 2);
  }
  static float* up_f32(const Gguf& g, const std::string& name) {
    const Tensor& t = g.tensors.at(name); size_t n = 1; for (auto d : t.dims) n *= d;
    const uint8_t* raw = g.tdata(t);
    if (t.type == 0) return (float*)dev_upload(raw, n * 4);
    std::vector<float> f(n); for (size_t i = 0; i < n; i++) f[i] = rd_elem(t, raw, i);
    return (float*)dev_upload(f.data(), n * 4);
  }
  void load(const char* path) {
    Gguf g = load_gguf(path);
    if (g.sval.at("clip.projector_type") != "qwen3vl_merger") { fprintf(stderr, "vision: unsupported projector %s\n", g.sval.at("clip.projector_type").c_str()); exit(1); }
    if ((int)g.nval.at("clip.vision.embedding_length") != D || (int)g.nval.at("clip.vision.block_count") != NL) { fprintf(stderr, "vision: unexpected tower shape\n"); exit(1); }
    proj = (int)g.nval.at("clip.vision.projection_dim");
    CB(cublasCreate(&cb));
    // patch embedding: the two temporal kernels see the same still image, so their sum is the kernel
    {
      const Tensor &t0 = g.tensors.at("v.patch_embd.weight"), &t1 = g.tensors.at("v.patch_embd.weight.1");
      const size_t n = (size_t)D * 768; std::vector<uint16_t> s(n);
      const uint8_t *a = g.tdata(t0), *b = g.tdata(t1);
      for (size_t i = 0; i < n; i++) s[i] = f32_to_f16(rd_elem(t0, a, i) + rd_elem(t1, b, i));
      pe_w = (half*)dev_upload(s.data(), n * 2);
    }
    pe_b = up_f32(g, "v.patch_embd.bias"); pos = up_f32(g, "v.position_embd.weight");
    for (int l = 0; l < NL; l++) {
      auto nm = [&](const char* s) { return "v.blk." + std::to_string(l) + "." + s; };
      Blk b; b.qkv_w = up_half(g, nm("attn_qkv.weight")); b.qkv_b = up_f32(g, nm("attn_qkv.bias")); b.out_w = up_half(g, nm("attn_out.weight")); b.out_b = up_f32(g, nm("attn_out.bias"));
      b.up_w = up_half(g, nm("ffn_up.weight")); b.up_b = up_f32(g, nm("ffn_up.bias")); b.down_w = up_half(g, nm("ffn_down.weight")); b.down_b = up_f32(g, nm("ffn_down.bias"));
      b.ln1_w = up_f32(g, nm("ln1.weight")); b.ln1_b = up_f32(g, nm("ln1.bias")); b.ln2_w = up_f32(g, nm("ln2.weight")); b.ln2_b = up_f32(g, nm("ln2.bias")); L.push_back(b);
    }
    post_w = up_f32(g, "v.post_ln.weight"); post_b = up_f32(g, "v.post_ln.bias");
    mm0_w = up_half(g, "mm.0.weight"); mm0_b = up_f32(g, "mm.0.bias"); mm2_w = up_half(g, "mm.2.weight"); mm2_b = up_f32(g, "mm.2.bias");
  }
  void reserve(size_t n) {
    if (n <= cap_n) return;
    if (cap_n) { cudaFree(X); cudaFree(T); cudaFree(Q); cudaFree(K); cudaFree(V); cudaFree(Hh); cudaFree(Ah); }
    cap_n = n; CK(cudaMalloc(&X, n * D * 4)); CK(cudaMalloc(&T, n * (size_t)std::max(FF, 3 * D) * 4)); CK(cudaMalloc(&Q, n * D * 4)); CK(cudaMalloc(&K, n * D * 4)); CK(cudaMalloc(&V, n * D * 4));
    CK(cudaMalloc(&Hh, n * (size_t)std::max(FF, 768) * 2)); CK(cudaMalloc(&Ah, n * (size_t)D * 2));
  }
  void gemm(const half* W, const half* A, float* Y, int N, int K, int R, cudaStream_t st) {   // Y[R,N] = A[R,K] . W[N,K]^T
    const float one = 1.f, zero = 0.f; CB(cublasSetStream(cb, st));
    CB(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, R, K, &one, W, CUDA_R_16F, K, A, CUDA_R_16F, K, &zero, Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
  // pixels: device float [3,H,W] normalised; out: device float [(H/32)*(W/32), proj]. Returns the number of output tokens.
  int encode_f32(const float* pixd, int H, int W, float* out, cudaStream_t st) override { return encode(pixd, H, W, out, st); }
  int encode(const float* pixd, int H, int W, float* out, cudaStream_t st) {
    if (H % 32 || W % 32) { fprintf(stderr, "vision: image sides must be multiples of 32\n"); exit(1); }
    const int gy = H / PS, gx = W / PS, mx = gx / MG, n = gy * gx; reserve(n);
    im2col<<<n, 256, 0, st>>>(pixd, Ah, H, W, mx);
    gemm(pe_w, Ah, T, D, 768, n, st);
    patch_finish<<<n, 256, 0, st>>>(X, T, pe_b, pos, gy, gx, mx);
    for (int l = 0; l < NL; l++) {
      const Blk& b = L[l];
      ln_h<<<n, 128, 0, st>>>(X, b.ln1_w, b.ln1_b, Ah);
      gemm(b.qkv_w, Ah, T, 3 * D, D, n, st);
      qkv_rope<<<n, 256, 0, st>>>(T, b.qkv_b, Q, K, V, n, mx);
      attn<<<dim3((n + 127) / 128, NH), 128, 0, st>>>(Q, K, V, Ah, n);
      gemm(b.out_w, Ah, T, D, D, n, st);
      bias_res<<<n, 256, 0, st>>>(X, T, b.out_b, D);
      ln_h<<<n, 128, 0, st>>>(X, b.ln2_w, b.ln2_b, Ah);
      gemm(b.up_w, Ah, T, FF, D, n, st);
      bias_gelu_h<<<n, 256, 0, st>>>(T, b.up_b, Hh, FF);
      gemm(b.down_w, Hh, T, D, FF, n, st);
      bias_res<<<n, 256, 0, st>>>(X, T, b.down_b, D);
    }
    ln_h<<<n, 128, 0, st>>>(X, post_w, post_b, Ah);                    // post LN -> fp16 [n, 1152] = [n/4, 4608]
    gemm(mm0_w, Ah, T, 4608, 4608, n / 4, st);
    bias_gelu_h<<<n / 4, 256, 0, st>>>(T, mm0_b, Hh, 4608);
    gemm(mm2_w, Hh, T, proj, 4608, n / 4, st);
    bias_out<<<n / 4, 256, 0, st>>>(T, mm2_b, out, proj);
    return n / 4;
  }
};
}  // namespace vis
