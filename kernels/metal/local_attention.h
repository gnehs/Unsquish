// Shared core for the windowed attention kernels. Included as the `header` of
// mx.fast.metal_kernel (Python) or mlx_rs::fast::metal_kernel (Rust).
//
// One simdgroup owns 16 queries (a TQH x TQW block of one image) and streams a
// rectangle of keys in blocks of 32 through the M5 neural accelerators
// (MetalPerformancePrimitives matmul2d 16x32x16), with an online softmax.
// Keys are gathered per lane, so a rectangle never has to be contiguous.
//
// With LA_PORTABLE defined, the matmuls run on the shader cores instead, as 8x8
// simdgroup matrices, for GPUs without neural accelerators (M1 to M4). The fragments
// keep their layouts, except that the scores are ordered by key as la_key says.
#ifndef LA_PORTABLE
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;

// Lane layout of a 16x16 cooperative fragment, as MLX's steel NAX code uses it:
// each lane owns rows {row, row + 8} and columns {col .. col + 3}.
inline short2 la_frag_coord(ushort lane) {
  const short qid = lane >> 2;
  const short row = (qid & 4) | ((lane >> 1) & 3);
  const short col = ((qid & 2) | (lane & 1)) * 4;
  return short2(col, row);
}

// The lane whose fragment coordinate is (cb * 4, cy), the inverse of la_frag_coord.
inline ushort la_lane(short cy, short cb) {
  return ushort(((cy >> 2) << 4) | ((cb >> 1) << 3) | ((cy & 3) << 1) | (cb & 1));
}

#ifdef LA_PORTABLE
// An 8x8 simdgroup matrix whose lane at coord holds x0, x1 at row cy, columns cx/2, cx/2 + 1.
inline simdgroup_float8x8 la_tile(float x0, float x1) {
  simdgroup_float8x8 m;
  reinterpret_cast<thread float2&>(m.thread_elements()) = float2(x0, x1);
  return m;
}

inline void la_untile(simdgroup_float8x8 m, thread float* x) {
  const float2 v = reinterpret_cast<thread float2&>(m.thread_elements());
  x[0] = v.x;
  x[1] = v.y;
}
#endif

// The key, within a block of 32, of score s[h*8 + i*4 + j] at the lane at coord. The
// portable matmuls produce the scores in the order of their 8x8 tiles.
inline short la_key(short2 coord, short h, short j) {
#ifdef LA_PORTABLE
  return h * 16 + (j >> 1) * 8 + coord.x / 2 + (j & 1);
#else
  return h * 16 + coord.x + j;
#endif
}

// Fragment layouts, for the lane at coord (cx, cy), i in {0, 1}, j in 0..3:
//   a (16x16):           a[i*4 + j]       = A[cy + 8i][cx + j]
//   b (16x32):           b[g*8 + i*4 + j] = B[cy + 8i][g*16 + cx + j]
//   b transposed (32x16): b[r*4 + j]      = B^T[cy + 8r][cx + j], r in 0..3
//   c (16x32):           c[h*8 + i*4 + j] = C[cy + 8i][h*16 + cx + j]
// except that scores (QK^T) sit at key la_key(coord, h, j).
// The int8 a (16x32) and b (32x32, transposed) widen the column index to g*16 + cx + j.

// c[16] (16x32, fp32) += a[8] (16x16) * b[16] (16x32, or its transpose 32x16).
// relaxed_precision must stay true: with it false, fp32 operands take a
// different cooperative-tensor layout and this lane mapping is wrong. With it
// true, fp32 operands are rounded to roughly 10 mantissa bits.
template <typename TA, typename TB, bool TRANSPOSE_B>
inline void la_mma(thread float* c, thread const TA* a, thread const TB* b, short2 coord) {
#ifdef LA_PORTABLE
  // 8x8 simdgroup matrices, filled straight from the fragments: tile column c' of a
  // 16-wide fragment group t is fragment column pi(t, c') = 2c' - (c' & 1) + 2t, the same
  // for every operand, and scores are ordered by key as the tiles produce them (la_key).
  simdgroup_float8x8 at[2][2];
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; i++) {
#pragma clang loop unroll(full)
    for (short t = 0; t < 2; t++) {
      at[i][t] = la_tile(float(a[i * 4 + 2 * t]), float(a[i * 4 + 2 * t + 1]));
    }
  }
  if (TRANSPOSE_B) {
    // B^T tile (r, t) holds keys 8r + row; B tile (t, r) is its transpose, element
    // (row, col) taken from the lane that holds (col, row).
    const ushort src[2] = {la_lane(coord.x / 2, coord.y >> 1), la_lane(coord.x / 2 + 1, coord.y >> 1)};
    const bool odd = coord.y & 1;
#pragma clang loop unroll(full)
    for (short r = 0; r < 4; r++) {
      simdgroup_float8x8 bt[2];
#pragma clang loop unroll(full)
      for (short t = 0; t < 2; t++) {
        const float2 v = float2(float(b[r * 4 + 2 * t]), float(b[r * 4 + 2 * t + 1]));
        float x[2];
#pragma clang loop unroll(full)
        for (short e = 0; e < 2; e++) {
          const float2 w = simd_shuffle(v, src[e]);
          x[e] = odd ? w.y : w.x;
        }
        bt[t] = la_tile(x[0], x[1]);
      }
#pragma clang loop unroll(full)
      for (short i = 0; i < 2; i++) {
        const short ci = (r >> 1) * 8 + i * 4 + (r & 1) * 2;
        simdgroup_float8x8 ct = la_tile(c[ci], c[ci + 1]);
        simdgroup_multiply_accumulate(ct, at[i][0], bt[0], ct);
        simdgroup_multiply_accumulate(ct, at[i][1], bt[1], ct);
        la_untile(ct, c + ci);
      }
    }
  } else {
    // B rows are keys 8k + row, in the order the scores (and so a) hold them.
#pragma clang loop unroll(full)
    for (short g = 0; g < 2; g++) {
#pragma clang loop unroll(full)
      for (short t = 0; t < 2; t++) {
        simdgroup_float8x8 bt[2];
#pragma clang loop unroll(full)
        for (short k = 0; k < 2; k++) {
          const short bi = g * 8 + k * 4 + 2 * t;
          bt[k] = la_tile(float(b[bi]), float(b[bi + 1]));
        }
#pragma clang loop unroll(full)
        for (short i = 0; i < 2; i++) {
          const short ci = g * 8 + i * 4 + 2 * t;
          simdgroup_float8x8 ct = la_tile(c[ci], c[ci + 1]);
          simdgroup_multiply_accumulate(ct, at[i][0], bt[0], ct);
          simdgroup_multiply_accumulate(ct, at[i][1], bt[1], ct);
          la_untile(ct, c + ci);
        }
      }
    }
  }
#else
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, TRANSPOSE_B, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<TA, TB, float>();
  auto cb = op.template get_right_input_cooperative_tensor<TA, TB, float>();
  auto cc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ca)>,
      metal::remove_addrspace_t<decltype(cb)>,
      float>();
#pragma clang loop unroll(full)
  for (short i = 0; i < 8; i++) {
    ca[i] = a[i];
  }
#pragma clang loop unroll(full)
  for (short i = 0; i < 16; i++) {
    cb[i] = b[i];
    cc[i] = c[i];
  }
  op.run(ca, cb, cc);
#pragma clang loop unroll(full)
  for (short i = 0; i < 16; i++) {
    c[i] = cc[i];
  }
#endif
}

// c[16] (16x32, int32) += a[16] (16x32 int8) * b[32] (32x32 int8, transposed).
// Each lane's a is its bf16-layout q fragments f = 2c and 2c + 1 back to back; b
// element g*16 + r*4 + j is key coord.y + 8r, column g*16 + coord.x + j.
inline void la_mma_i8(thread int* c, thread const int8_t* a, thread const int8_t* b, short2 coord) {
#ifdef LA_PORTABLE
  // One k at a time with shuffles. Only the kernel tests run it: int8 is for the
  // neural accelerators, so the models load in bf16 without them.
#pragma clang loop unroll(full)
  for (short k = 0; k < 32; k++) {
    const short kc = k & 15;
    int ak[2];
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; i++) {
      ak[i] = simd_shuffle(int(a[(k >> 4) * 8 + i * 4 + (k & 3)]), la_lane(coord.y, kc >> 2));
    }
    // Score column la_key(coord, h, j) is key row group 2h + (j >> 1) of the lane
    // whose row is cx/2 + (j & 1).
    int bk[2][4];
#pragma clang loop unroll(full)
    for (short j = 0; j < 4; j++) {
      const short e = (k >> 4) * 16 + (k & 3);
      const int4 rows = simd_shuffle(
          int4(b[e], b[e + 4], b[e + 8], b[e + 12]), la_lane(coord.x / 2 + (j & 1), kc >> 2));
#pragma clang loop unroll(full)
      for (short h = 0; h < 2; h++) {
        bk[h][j] = rows[2 * h + (j >> 1)];
      }
    }
#pragma clang loop unroll(full)
    for (short h = 0; h < 2; h++) {
#pragma clang loop unroll(full)
      for (short i = 0; i < 2; i++) {
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; j++) {
          c[h * 8 + i * 4 + j] += ak[i] * bk[h][j];
        }
      }
    }
  }
#else
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
  auto cb = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
  auto cc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ca)>,
      metal::remove_addrspace_t<decltype(cb)>,
      int>();
#pragma clang loop unroll(full)
  for (short i = 0; i < 16; i++) {
    ca[i] = a[i];
    cc[i] = c[i];
  }
#pragma clang loop unroll(full)
  for (short i = 0; i < 32; i++) {
    cb[i] = b[i];
  }
  op.run(ca, cb, cc);
#pragma clang loop unroll(full)
  for (short i = 0; i < 16; i++) {
    c[i] = cc[i];
  }
#endif
}

// Online-softmax state of one simdgroup's 16 queries. Element layout of q and
// o: fragment f (head-dim columns f*16 .. f*16+15), row i (query row + 8*i),
// column j  ->  index f*8 + i*4 + j.
//
// QK is T, or int8_t for SageAttention-style scores: Q quantized per token, K
// centred per head (which shifts each query's scores by a constant) and quantized
// with one scale per head, the int8 products accumulated in int32 at twice the bf16
// rate and scaled by q_scale * k_scale. P and V stay in T.
template <typename T, typename QK, int D>
struct LocalAttention {
  constant static constexpr int F = D / 16;
  constant static constexpr bool INT8 = metal::is_same_v<QK, int8_t>;
  QK q[D / 2];
  float q_scale[2];
  float o[D / 2];
  float m[2];
  float l[2];
  short2 coord;

  // Query tile rows that are outside the image load zeros and are never stored.
  // q_scales points at each query row's scale, k_scale is the head's (both ignored
  // unless INT8).
  void load_q(const device QK* q_rows[2], const device float* q_scales[2], float k_scale) thread {
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; i++) {
      q_scale[i] = INT8 && q_rows[i] != nullptr ? *q_scales[i] * k_scale : 1.0f;
    }
#pragma clang loop unroll(full)
    for (short f = 0; f < F; f++) {
#pragma clang loop unroll(full)
      for (short i = 0; i < 2; i++) {
        const vec<QK, 4> v = q_rows[i] == nullptr
            ? vec<QK, 4>(0)
            : *(const device vec<QK, 4>*)(q_rows[i] + f * 16 + coord.x);
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; j++) {
          q[f * 8 + i * 4 + j] = v[j];
        }
      }
    }
#pragma clang loop unroll(full)
    for (short k = 0; k < D / 2; k++) {
      o[k] = 0.0f;
    }
    m[0] = m[1] = -INFINITY;
    l[0] = l[1] = 0.0f;
  }

  // Attend to the keys of rect = [y0, y0+rows) x [x0, x0+cols) of one plane.
  // Query row i sees key (ky, kx) iff ky - top[i] in [0, wh) and kx - left[i]
  // in [0, ww). k_plane / v_plane point at token (0, 0) of the plane at this head.
  void attend(
      const device QK* k_plane,
      const device T* v_plane,
      int token_stride,
      int width,
      int y0,
      int x0,
      int rows,
      int cols,
      thread const int* top,
      thread const int* left,
      int wh,
      int ww,
      float scale_log2) thread {
    const int n = rows * cols;
    // Key p of the rectangle sits at row p / cols. Integer division by a runtime value is
    // slow on the GPU; (p + 0.5) / cols in float stays at least 0.5 / cols away from the
    // next integer, far more than float rounding at these sizes, so floor() is exact.
    const float inv_cols = 1.0f / float(cols);
    // Keys this lane loads (K and V rows) and keys whose scores it owns.
    const short load_key[4] = {
        short(coord.y), short(coord.y + 8), short(coord.y + 16), short(coord.y + 24)};
    for (int base = 0; base < n; base += 32) {
      const device QK* k_rows[4];
      const device T* v_rows[4];
#pragma clang loop unroll(full)
      for (short r = 0; r < 4; r++) {
        const int p = min(base + load_key[r], n - 1);
        const int py = int((float(p) + 0.5f) * inv_cols);
        const int token = (y0 + py) * width + x0 + p - py * cols;
        k_rows[r] = k_plane + token * token_stride + coord.x;
        v_rows[r] = v_plane + token * token_stride + coord.x;
      }

      float s[16];
      if constexpr (INT8) {
        int si[16];
#pragma clang loop unroll(full)
        for (short k = 0; k < 16; k++) {
          si[k] = 0;
        }
#pragma clang loop unroll(full)
        for (short c = 0; c < D / 32; c++) {
          int8_t kb[32];
#pragma clang loop unroll(full)
          for (short g = 0; g < 2; g++) {
#pragma clang loop unroll(full)
            for (short r = 0; r < 4; r++) {
              const vec<int8_t, 4> v =
                  *(const device vec<int8_t, 4>*)(k_rows[r] + c * 32 + g * 16);
#pragma clang loop unroll(full)
              for (short j = 0; j < 4; j++) {
                kb[g * 16 + r * 4 + j] = v[j];
              }
            }
          }
          la_mma_i8(si, q + c * 16, kb, coord);
        }
#pragma clang loop unroll(full)
        for (short k = 0; k < 16; k++) {
          s[k] = float(si[k]);
        }
      } else {
#pragma clang loop unroll(full)
        for (short k = 0; k < 16; k++) {
          s[k] = 0.0f;
        }
#pragma clang loop unroll(full)
        for (short f = 0; f < F; f++) {
          T kb[16];
#pragma clang loop unroll(full)
          for (short r = 0; r < 4; r++) {
            const vec<T, 4> v = *(const device vec<T, 4>*)(k_rows[r] + f * 16);
#pragma clang loop unroll(full)
            for (short j = 0; j < 4; j++) {
              kb[r * 4 + j] = v[j];
            }
          }
          la_mma<T, T, true>(s, q + f * 8, kb, coord);
        }
      }

      // Mask and fold this block into the running max and sum.
      float block_max[2] = {-INFINITY, -INFINITY};
#pragma clang loop unroll(full)
      for (short h = 0; h < 2; h++) {
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; j++) {
          const int p = base + la_key(coord, h, j);
          const int py = int((float(p) + 0.5f) * inv_cols);
          const int ky = y0 + py;
          const int kx = x0 + p - py * cols;
#pragma clang loop unroll(full)
          for (short i = 0; i < 2; i++) {
            const bool allowed = p < n && uint(ky - top[i]) < uint(wh) &&
                uint(kx - left[i]) < uint(ww);
            const short e = h * 8 + i * 4 + j;
            s[e] = allowed ? s[e] * (scale_log2 * q_scale[i]) : -INFINITY;
            block_max[i] = max(block_max[i], s[e]);
          }
        }
      }
      float factor[2];
#pragma clang loop unroll(full)
      for (short i = 0; i < 2; i++) {
        block_max[i] = max(block_max[i], simd_shuffle_xor(block_max[i], ushort(1)));
        block_max[i] = max(block_max[i], simd_shuffle_xor(block_max[i], ushort(8)));
        const float new_max = max(m[i], block_max[i]);
        const float safe = new_max == -INFINITY ? 0.0f : new_max;
        factor[i] = exp2(m[i] - safe);
        m[i] = new_max;
        float sum = 0.0f;
#pragma clang loop unroll(full)
        for (short h = 0; h < 2; h++) {
#pragma clang loop unroll(full)
          for (short j = 0; j < 4; j++) {
            const short e = h * 8 + i * 4 + j;
            s[e] = exp2(s[e] - safe);
            sum += s[e];
          }
        }
        sum += simd_shuffle_xor(sum, ushort(1));
        sum += simd_shuffle_xor(sum, ushort(8));
        l[i] = l[i] * factor[i] + sum;
      }
      // Once the running max settles, most blocks leave it unchanged: skip the rescale.
      if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
#pragma clang loop unroll(full)
        for (short f = 0; f < F; f++) {
#pragma clang loop unroll(full)
          for (short i = 0; i < 2; i++) {
#pragma clang loop unroll(full)
            for (short j = 0; j < 4; j++) {
              o[f * 8 + i * 4 + j] *= factor[i];
            }
          }
        }
      }

      T p[16];
#pragma clang loop unroll(full)
      for (short k = 0; k < 16; k++) {
        p[k] = T(s[k]);
      }
      // O[:, f*16 .. f*16+31] += P[:, h*16 .. h*16+15] @ V[h*16 .. h*16+15, ...]
#pragma clang loop unroll(full)
      for (short f = 0; f < F; f += 2) {
#pragma clang loop unroll(full)
        for (short h = 0; h < 2; h++) {
          T vb[16];
#pragma clang loop unroll(full)
          for (short g = 0; g < 2; g++) {
#pragma clang loop unroll(full)
            for (short i = 0; i < 2; i++) {
              const vec<T, 4> v =
                  *(const device vec<T, 4>*)(v_rows[h * 2 + i] + (f + g) * 16);
#pragma clang loop unroll(full)
              for (short j = 0; j < 4; j++) {
                vb[g * 8 + i * 4 + j] = v[j];
              }
            }
          }
          la_mma<T, T, false>(o + f * 8, p + h * 8, vb, coord);
        }
      }
    }
  }

  // Rows that saw no key (every plane masked out) produce zeros.
  void store(device T* out_rows[2]) thread {
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; i++) {
      if (out_rows[i] == nullptr) {
        continue;
      }
      const float inv = l[i] > 0.0f ? 1.0f / l[i] : 0.0f;
#pragma clang loop unroll(full)
      for (short f = 0; f < F; f++) {
        vec<T, 4> v;
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; j++) {
          v[j] = T(o[f * 8 + i * 4 + j] * inv);
        }
        *(device vec<T, 4>*)(out_rows[i] + f * 16 + coord.x) = v;
      }
    }
  }
};
