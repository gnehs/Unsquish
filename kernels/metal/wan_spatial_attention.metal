// Wan spatial attention: shifted (border-clamped) WH x WW windows over a
// temporal window of key frames. Q/K/V/out are [B, frames*H*W, HEADS, D].
// Grid (threads): (ceil(W / (TQW*SGX)) * 32*SGX*SGY, ceil(H / (TQH*SGY)) * FRAMES, B*HEADS),
// threadgroup (32*SGX*SGY, 1, 1). Simdgroups tile SGY x SGX query blocks of TQH x TQW.
// Template: T, H, W, D, HEADS, FRAMES, KEY_FRAMES, QK_OFFSET (query_frame_offset -
// key_frame_offset), WH, WW (already min'ed with H, W), TWIN, TQH, TQW, SGX, SGY,
// QK8. With QK8, q and k are int8 with float32 q_scale [B, frames*H*W, HEADS] and
// k_scale [B, HEADS]; otherwise both scales are ignored.
constexpr int N = H * W;
constexpr int NTY = (H + TQH * SGY - 1) / (TQH * SGY);
const float scale_log2 = 1.4426950408889634f / metal::sqrt(float(D));
const uint sg = simdgroup_index_in_threadgroup;
const uint3 tg = threadgroup_position_in_grid;
const int frame = tg.y / NTY;
const int qy0 = ((tg.y % NTY) * SGY + sg / SGX) * TQH;
const int qx0 = (tg.x * SGX + sg % SGX) * TQW;
const int batch = tg.z / HEADS;
const int head = tg.z % HEADS;
if (qy0 >= H || qx0 >= W) {
  return;
}

using QK = metal::conditional_t<QK8, int8_t, T>;
LocalAttention<T, QK, D> state;
state.coord = la_frag_coord(thread_index_in_simdgroup);
int top[2], left[2];
const device QK* q_rows[2];
const device float* q_scales[2];
device T* out_rows[2];
for (short i = 0; i < 2; i++) {
  const int r = state.coord.y + 8 * i;
  const int qy = qy0 + r / TQW;
  const int qx = qx0 + r % TQW;
  const bool valid = qy < H && qx < W;
  top[i] = clamp(min(qy, H - 1) - WH / 2, 0, H - WH);
  left[i] = clamp(min(qx, W - 1) - WW / 2, 0, W - WW);
  const int offset = ((batch * FRAMES * N + frame * N + qy * W + qx) * HEADS + head) * D;
  q_rows[i] = valid ? q + offset : nullptr;
  q_scales[i] = q_scale + offset / D;
  out_rows[i] = valid ? out + offset : nullptr;
}
state.load_q(q_rows, q_scales, QK8 ? k_scale[batch * HEADS + head] : 1.0f);

const int y0 = clamp(qy0 - WH / 2, 0, H - WH);
const int x0 = clamp(qx0 - WW / 2, 0, W - WW);
const int y1 = clamp(min(qy0 + TQH, H) - 1 - WH / 2, 0, H - WH) + WH;
const int x1 = clamp(min(qx0 + TQW, W) - 1 - WW / 2, 0, W - WW) + WW;
const int qt = frame + QK_OFFSET;
for (int kt = max(0, qt - TWIN + 1); kt < min(KEY_FRAMES, qt + 1); kt++) {
  const int plane = ((batch * KEY_FRAMES + kt) * N * HEADS + head) * D;
  state.attend(
      k + plane, v + plane, HEADS * D, W, y0, x0, y1 - y0, x1 - x0, top, left, WH, WW,
      scale_log2);
}
state.store(out_rows);
