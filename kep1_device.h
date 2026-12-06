// KEP1 integer arithmetic adapted from NEB v1.0.1, see LICENSE.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "kep1_layout.h"

namespace kep1 {
constexpr int BLOCK_LEN = 64;
constexpr int NEB2_MAX_LAYERS = 6;
constexpr int NEB2_KEP1 = 1;
enum { NEB2_CONV1D = 1, NEB2_LINEAR = 3 };
typedef struct {
  int kind, cin, cout, k, stride, pad, pool;
  int s, sb, su;
  int in_len, in_off, nsrc, src[2];
  /* derived by the table: conv_len is the length or side of the convolution output, out_len the same after the
   * pooling (conv_len / pool, the rest dropped), nw the weight count, w_off the offset of the layer in the model */
  int conv_len, out_len, nw, w_off;
} neb2_layer;

typedef struct {
  int id, nin, nlayers, nweights;
  neb2_layer l[NEB2_MAX_LAYERS];
} neb2_arch;

static __aicore__ inline int clipi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* rshift of spec/shares.md section 2, with rshift(x, 0) = x. Operands stay far below 2^30 (section 4.2). */
static __aicore__ inline int32_t rshift(int32_t x, int n) { return n == 0 ? x : (x + ((int32_t)1 << (n - 1))) >> n; }

static __aicore__ inline void put_le32(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

/* Sizes of a layer: values of one input (all channels), of the convolution grid and of the pooled output. */
static __aicore__ inline int in_size(const neb2_layer *L) { return L->cin * L->in_len; }
static __aicore__ inline int conv_size(const neb2_layer *L) { return L->cout * L->conv_len; }
static __aicore__ inline int out_size(const neb2_layer *L) { return L->cout * L->out_len; }

/* The buffers of one sample, per layer: the input values `in`, the shifted sums y and the clipped activations on the
 * convolution grid, the pooled output and the grid position of each pooled maximum, the error on the pooled output,
 * the error on the grid (d) and the error sent to the input (m). */
typedef struct {
  __gm__ int8_t *in, *a;
  __gm__ int32_t *y, *arg, *e, *d, *mm;
  __gm__ int8_t *out;
} layer_buf;

typedef struct {
  layer_buf b[NEB2_MAX_LAYERS];
} work;

static __aicore__ inline void init_work(const neb2_arch *A, work *W, __gm__ uint8_t *p) {
  for (int i = 0; i < A->nlayers; i++) {
    const neb2_layer *L = &A->l[i];
    const size_t ni = (size_t)in_size(L), nc = (size_t)conv_size(L), no = (size_t)out_size(L);
    layer_buf *B = &W->b[i];
#define TAKE(ptr, type, count) do { ptr = (__gm__ type *)p; p += ((count) * sizeof(type) + 63) & ~(size_t)63; } while (0)
    TAKE(B->in, int8_t, ni);
    TAKE(B->mm, int32_t, ni);
    TAKE(B->a, int8_t, nc);
    TAKE(B->y, int32_t, nc);
    TAKE(B->d, int32_t, nc);
    TAKE(B->out, int8_t, no);
    TAKE(B->arg, int32_t, no);
    TAKE(B->e, int32_t, no);
#undef TAKE
  }
}

/* The input of layer i: a span of the sample, or the concatenated pooled outputs of its sources. */
static __aicore__ inline void gather_input(const neb2_arch *A, work *W, int i, const __gm__ uint8_t *x) {
  const neb2_layer *L = &A->l[i];
  __gm__ int8_t *in = W->b[i].in;
  if (L->nsrc == 0) {
    for (int j = 0; j < in_size(L); j++) in[j] = (int8_t)x[L->in_off + j];
    return;
  }
  int at = 0;
  for (int s = 0; s < L->nsrc; s++) {
    const neb2_layer *S = &A->l[L->src[s]];
    for (int j = 0; j < out_size(S); j++) in[at + j] = W->b[L->src[s]].out[j];
    at += out_size(S);
  }
}

/* Forward pass of layer i (section 4.1): z, y = rshift(z, S), a = clip(y), then the pooling. */
static __aicore__ inline void forward_layer(const neb2_arch *A, const __gm__ int8_t *wl, work *W, int i) {
  const neb2_layer *L = &A->l[i];
  layer_buf *B = &W->b[i];
  const __gm__ int8_t *in = B->in;
  if (L->kind == NEB2_LINEAR) {
    for (int o = 0; o < L->cout; o++) {
      int32_t z = 0;
      const __gm__ int8_t *w = wl + (size_t)o * L->cin;
      for (int j = 0; j < L->cin; j++) z += (int32_t)w[j] * in[j];
      B->y[o] = rshift(z, L->s);
      B->a[o] = (int8_t)clipi(B->y[o], -8, 7);
      B->out[o] = B->a[o];
      B->arg[o] = o;
    }
    return;
  }
  const int n = L->in_len, cl = L->conv_len, k = L->k, st = L->stride, pad = L->pad;
  if (L->kind == NEB2_CONV1D) {
    for (int o = 0; o < L->cout; o++)
      for (int p = 0; p < cl; p++) {
        const int g = o * cl + p;
        int32_t z = 0;
        for (int c = 0; c < L->cin; c++) {
          const __gm__ int8_t *w = wl + ((size_t)o * L->cin + c) * k;
          const __gm__ int8_t *row = in + (size_t)c * n;
          for (int t = 0; t < k; t++) {
            const int q = p * st + t - pad;
            if (q >= 0 && q < n) z += (int32_t)w[t] * row[q];
          }
        }
        B->y[g] = rshift(z, L->s);
        B->a[g] = (int8_t)clipi(B->y[g], -8, 7);
      }
    const int ol = L->out_len, pl = L->pool;
    for (int o = 0; o < L->cout; o++)
      for (int j = 0; j < ol; j++) {
        int best = o * cl + j * pl;
        for (int t = 1; t < pl; t++)
          if (B->a[o * cl + j * pl + t] > B->a[best]) best = o * cl + j * pl + t;
        B->out[o * ol + j] = B->a[best];
        B->arg[o * ol + j] = best;
      }
  }
}

/* Backward pass of layer i (section 4.2): route e through the pooling, mask, add d (x) in to the layer's gradient,
 * and when the layer reads other layers, send clip(rshift(W^T d, SB)) to their errors. */
static __aicore__ inline void backward_layer(const neb2_arch *A, const __gm__ int8_t *wl, __gm__ int32_t *gl, work *W, int i) {
  const neb2_layer *L = &A->l[i];
  layer_buf *B = &W->b[i];
  const __gm__ int8_t *in = B->in;
  const int send = L->nsrc > 0;
  if (send)
    for (int j = 0; j < in_size(L); j++) B->mm[j] = 0;
  if (L->kind == NEB2_LINEAR) {
    const int nc = conv_size(L);
    for (int j = 0; j < nc; j++) B->d[j] = 0;
    for (int j = 0; j < out_size(L); j++) B->d[B->arg[j]] = B->e[j];
    // The output layer remains unmasked even when its activation is saturated.
    if (i != A->nlayers - 1)
      for (int j = 0; j < nc; j++)
        if (B->y[j] < -8 || B->y[j] > 7) B->d[j] = 0;
    for (int o = 0; o < L->cout; o++) {
      const int32_t d = B->d[o];
      if (d == 0) continue;
      __gm__ int32_t *g = gl + (size_t)o * L->cin;
      const __gm__ int8_t *w = wl + (size_t)o * L->cin;
      for (int j = 0; j < L->cin; j++) g[j] += d * in[j];
      if (send)
        for (int j = 0; j < L->cin; j++) B->mm[j] += d * w[j];
    }
  } else if (L->kind == NEB2_CONV1D) {
    const int n = L->in_len, cl = L->conv_len, k = L->k, st = L->stride, pad = L->pad;
    const int taps = L->cin * k;
    for (int o = 0; o < L->cout; o++) {
      const int grid_base = o * cl;
      const int pool_base = o * L->out_len;
      const size_t weight_base = (size_t)o * taps;
      constexpr int max_taps = 8 * 5; // KEP1 convolution has at most eight inputs and five taps.
      int32_t channel_gradient[max_taps] = {};
      int8_t channel_weights[max_taps];
      if (send)
        for (int j = 0; j < taps; j++) channel_weights[j] = wl[weight_base + j];
      // The pooling windows are disjoint. Only the saved winner can carry a gradient.
      for (int j = 0; j < L->out_len; j++) {
        const int32_t d = B->e[pool_base + j];
        if (d == 0) continue;
        const int winner = B->arg[pool_base + j];
        const int32_t y = B->y[winner];
        if (y < -8 || y > 7) continue;
        const int start = (winner - grid_base) * st - pad;
        const int first_tap = start < 0 ? -start : 0;
        const int end_tap = n - start < k ? n - start : k;
        for (int c = 0; c < L->cin; c++) {
          const int offset = c * k;
          for (int t = first_tap; t < end_tap; t++) {
            const int q = c * n + start + t;
            channel_gradient[offset + t] += d * in[q];
            if (send) B->mm[q] += d * channel_weights[offset + t];
          }
        }
      }
      for (int j = 0; j < taps; j++) gl[weight_base + j] += channel_gradient[j];
    }
  }
  if (!send) return;
  int at = 0;
  for (int s = 0; s < L->nsrc; s++) {
    const int src = L->src[s];
    const int ns = out_size(&A->l[src]);
    for (int j = 0; j < ns; j++) W->b[src].e[j] = clipi(rshift(B->mm[at + j], L->sb), -8, 7);
    at += ns;
  }
}

static __aicore__ inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static __aicore__ inline uint32_t load32_le(const uint8_t *p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static __aicore__ inline void g(uint32_t *s, int a, int b, int c, int d, uint32_t mx, uint32_t my) {
  s[a] = s[a] + s[b] + mx; s[d] = rotr32(s[d] ^ s[a], 16);
  s[c] = s[c] + s[d];      s[b] = rotr32(s[b] ^ s[c], 12);
  s[a] = s[a] + s[b] + my; s[d] = rotr32(s[d] ^ s[a], 8);
  s[c] = s[c] + s[d];      s[b] = rotr32(s[b] ^ s[c], 7);
}

static __aicore__ inline void round_fn(uint32_t s[16], const uint32_t m[16]) {
  g(s, 0, 4, 8, 12, m[0], m[1]);   g(s, 1, 5, 9, 13, m[2], m[3]);
  g(s, 2, 6, 10, 14, m[4], m[5]);  g(s, 3, 7, 11, 15, m[6], m[7]);
  g(s, 0, 5, 10, 15, m[8], m[9]);  g(s, 1, 6, 11, 12, m[10], m[11]);
  g(s, 2, 7, 8, 13, m[12], m[13]); g(s, 3, 4, 9, 14, m[14], m[15]);
}

static __aicore__ inline void permute(uint32_t m[16]) {
  const uint8_t MSG_PERM[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
  uint32_t t[16];
  for (int i = 0; i < 16; i++) t[i] = m[MSG_PERM[i]];
  for (int i = 0; i < 16; i++) m[i] = t[i];
}

/* Compression function. State words: 0..7 chaining value, 8..11 IV[0..3], 12 and 13 block counter (low, high),
 * 14 block length in bytes, 15 flags. Seven rounds, the message permuted between rounds. The first 8 output words
 * are the new chaining value, and the first 32 bytes of the root output when ROOT is set; callers use only these. */
static __aicore__ inline void compress(const uint32_t cv[8], const uint8_t block[BLOCK_LEN], uint32_t block_len, uint64_t counter,
                     uint32_t flags, uint32_t out[16]) {
  uint32_t m[16], s[16];
  for (int i = 0; i < 16; i++) m[i] = load32_le(block + 4 * i);
  for (int i = 0; i < 8; i++) s[i] = cv[i];
  s[8] = 0x6A09E667u; s[9] = 0xBB67AE85u;
  s[10] = 0x3C6EF372u; s[11] = 0xA54FF53Au;
  s[12] = (uint32_t)counter;
  s[13] = (uint32_t)(counter >> 32);
  s[14] = block_len;
  s[15] = flags;
  for (int r = 0; r < 7; r++) {
    round_fn(s, m);
    if (r < 6) permute(m);
  }
  for (int i = 0; i < 8; i++) {
    s[i] ^= s[i + 8];
    s[i + 8] ^= cv[i];
  }
  for (int i = 0; i < 16; i++) out[i] = s[i];
}

#define ROTL32(v, n) (((v) << (n)) | ((v) >> (32 - (n))))
#define QR(a, b, c, d)                                   \
  do {                                                   \
    a += b; d ^= a; d = ROTL32(d, 16);                   \
    c += d; b ^= c; b = ROTL32(b, 12);                   \
    a += b; d ^= a; d = ROTL32(d, 8);                    \
    c += d; b ^= c; b = ROTL32(b, 7);                    \
  } while (0)

static __aicore__ inline void sample_indices(const uint8_t key[32], uint32_t count,
                                              uint32_t counter, uint32_t out[16]) {
  uint32_t s[16], x[16];
  s[0] = 0x61707865u; s[1] = 0x3320646eu; s[2] = 0x79622d32u; s[3] = 0x6b206574u; /* "expand 32-byte k" */
  for (int i = 0; i < 8; i++) s[4 + i] = load32_le(key + 4 * i);
  s[12] = counter;
  s[13] = s[14] = s[15] = 0;
  for (int i = 0; i < 16; i++) x[i] = s[i];
  for (int r = 0; r < 4; r++) { /* one column round and one diagonal round per iteration */
    QR(x[0], x[4], x[8], x[12]);
    QR(x[1], x[5], x[9], x[13]);
    QR(x[2], x[6], x[10], x[14]);
    QR(x[3], x[7], x[11], x[15]);
    QR(x[0], x[5], x[10], x[15]);
    QR(x[1], x[6], x[11], x[12]);
    QR(x[2], x[7], x[8], x[13]);
    QR(x[3], x[4], x[9], x[14]);
  }
  for (int i = 0; i < 16; i++)
    out[i] = (uint32_t)(((uint64_t)(x[i] + s[i]) * count) >> 32);
}


// Only the 64-byte ticket preimage and 80-byte candidate header are hashed here.
static __aicore__ inline void hash_candidate(const uint8_t *input, int length, uint8_t *output) {
  const uint32_t iv[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
                          0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};
  uint32_t result[16];
  if (length == 64) {
    compress(iv, input, 64, 0, 1 | 2 | 8, result);
  } else {
    uint32_t cv[16];
    uint8_t tail[64] = {};
    compress(iv, input, 64, 0, 1, cv);
    for (int i = 0; i < 16; i++) tail[i] = input[64 + i];
    compress(cv, tail, 16, 0, 2 | 8, result);
  }
  for (int i = 0; i < 8; i++) put_le32(output + 4 * i, result[i]);
}

static __aicore__ inline neb2_arch architecture() {
  return {
      NEB2_KEP1, 784, 6, 26000,
      {{NEB2_CONV1D, 1, 8, 5, 1, 2, 4, 2, 0, 15, 583, 0, 0, {0, 0}, 583, 145, 40, 0},
       {NEB2_CONV1D, 8, 16, 5, 1, 2, 4, 4, 5, 15, 145, 0, 1, {0, 0}, 145, 36, 640, 40},
       {NEB2_CONV1D, 1, 8, 5, 1, 2, 4, 3, 0, 15, 201, 583, 0, {0, 0}, 201, 50, 40, 680},
       {NEB2_CONV1D, 8, 16, 5, 1, 2, 4, 4, 4, 15, 50, 0, 1, {2, 0}, 50, 12, 640, 720},
       {NEB2_LINEAR, 768, 32, 1, 1, 0, 1, 5, 5, 15, 1, 0, 2, {1, 3}, 1, 1, 24576, 1360},
       {NEB2_LINEAR, 32, 2, 1, 1, 0, 1, 4, 3, 12, 1, 0, 1, {4, 0}, 1, 1, 64, 25936}}};
}

static __aicore__ inline void prepare_dense_backward(const __gm__ uint8_t *rows,
                     const __gm__ uint32_t *indices, const __gm__ int8_t *weights,
                     __gm__ uint8_t *scratch, const __gm__ int32_t *sums,
                     int8_t errors[Samples][32]) {
  const neb2_arch arch = architecture();
  const neb2_arch *A = &arch;
  auto gradient = reinterpret_cast<__gm__ int32_t *>(scratch);
  // Cube writes the dense weight gradient in full before folding.
  for (int w = 0; w < A->l[4].w_off; w++) gradient[w] = 0;
  for (int w = A->l[5].w_off; w < A->nweights; w++) gradient[w] = 0;
  constexpr int dense = 4, last = 5;
  for (int b = 0; b < Samples; b++) {
    work W;
    init_work(A, &W, scratch + GradientBytes + b * SampleBytes);
    const int label = rows[(size_t)indices[b] * 785 + 784];
    for (int o = 0; o < A->l[dense].cout; o++) {
      int32_t sum = 0;
      for (int tile = 0; tile < DenseTiles; tile++)
        sum += sums[(tile * Samples + b) * DenseN + o];
      const int32_t shifted = rshift(sum, A->l[dense].s);
      const int8_t activation = (int8_t)clipi(shifted, -8, 7);
      W.b[dense].y[o] = shifted;
      W.b[dense].a[o] = activation;
      W.b[dense].out[o] = activation;
      W.b[dense].arg[o] = o;
    }
    gather_input(A, &W, last, rows);
    forward_layer(A, weights + A->l[last].w_off, &W, last);
    for (int o = 0; o < 2; o++)
      W.b[last].e[o] = clipi(W.b[last].out[o] - (o == label ? 7 : -8), -8, 7);
    backward_layer(A, weights + A->l[last].w_off, gradient + A->l[last].w_off, &W, last);
    for (int o = 0; o < 32; o++)
      errors[b][o] = W.b[dense].y[o] < -8 || W.b[dense].y[o] > 7 ? 0 : (int8_t)W.b[dense].e[o];
  }
}

static __aicore__ inline void gradient_digest(const __gm__ int8_t *weights,
                     __gm__ uint8_t *scratch, const __gm__ int32_t *sums, uint8_t *digest) {
  const neb2_arch arch = architecture();
  const neb2_arch *A = &arch;
  auto gradient = reinterpret_cast<__gm__ int32_t *>(scratch);
  constexpr int dense = 4;
  const auto &layer = A->l[dense];
  for (int b = 0; b < Samples; b++) {
    work W;
    init_work(A, &W, scratch + GradientBytes + b * SampleBytes);
    int input = 0;
    for (int src = 0; src < layer.nsrc; src++) {
      const int source = layer.src[src];
      for (int j = 0; j < out_size(&A->l[source]); j++, input++) {
        const int tile = 2 * DenseTiles + input / DenseN;
        const int32_t propagated = sums[(tile * Samples + b) * DenseN + input % DenseN];
        W.b[source].e[j] = clipi(rshift(propagated, layer.sb), -8, 7);
      }
    }
    for (int i = dense - 1; i >= 0; i--)
      backward_layer(A, weights + A->l[i].w_off, gradient + A->l[i].w_off, &W, i);
  }
  uint32_t folded[8] = {};
  for (int i = 0; i < A->nlayers; i++) {
    if (i == dense) continue;
    const neb2_layer &layer = A->l[i];
    for (int f = 0; f < layer.nw; f++) {
      const int32_t clipped = clipi(gradient[layer.w_off + f], -256, 256);
      folded[f & 7] += (uint32_t)clipped ^ ((uint32_t)f + 7919u * (i + 1));
    }
  }
  // Folding uses unsigned addition, so Cube tile order is equivalent to weight order.
  for (int group = 0; group < layer.cout / Samples; group++)
    for (int t = 0; t < DenseTiles; t++)
      for (int row = 0; row < Samples; row++) {
        const int tile_row = ((group * DenseTiles + t) * Samples + row) * DenseN;
        const int weight_row = (group * Samples + row) * layer.cin + t * DenseN;
        for (int k = 0; k < DenseN; k++) {
          const int32_t clipped = clipi(sums[tile_row + k], -256, 256);
          folded[k & 7] += (uint32_t)clipped ^ ((uint32_t)(weight_row + k) + 7919u * (dense + 1));
        }
      }
  for (int i = 0; i < 8; i++) put_le32(digest + 4 * i, folded[i]);
}

} // namespace kep1
