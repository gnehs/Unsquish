// Flash local GQA attention: query-centred half-open windows truncated at the
// borders, one window per KV plane. Q/out are [B, HQ, QF*H*W, D], K/V are
// [B, HKV, P*H*W, D], windows is int32 [P, 2] (wh, ww), plane_mask is bool [B, P].
// Grid (threads): (ceil(W / TQW) * 32*HQ/HKV, ceil(H / TQH) * QF, B*HKV),
// threadgroup (32*HQ/HKV, 1, 1). Simdgroup g handles query head kv_head*HQ/HKV + g,
// so the simdgroups of a threadgroup read identical keys.
// Template: T, H, W, D, HQ, HKV, QF, P, CP (condition planes, -1 for none), TWIN,
// TQH, TQW, QK8. With QK8, q and k are int8 with float32 q_scale [B, HQ, QF*H*W]
// and k_scale [B, HKV]; otherwise both scales are ignored.
constexpr int N = H * W;
constexpr int G = HQ / HKV;
constexpr int NTY = (H + TQH - 1) / TQH;
const float scale_log2 = 1.4426950408889634f / metal::sqrt(float(D));
const uint3 tg = threadgroup_position_in_grid;
const int qt = tg.y / NTY;
const int qy0 = (tg.y % NTY) * TQH;
const int qx0 = tg.x * TQW;
const int batch = tg.z / HKV;
const int kv_head = tg.z % HKV;
const int head = kv_head * G + simdgroup_index_in_threadgroup;

using QK = metal::conditional_t<QK8, int8_t, T>;
LocalAttention<T, QK, D> state;
state.coord = la_frag_coord(thread_index_in_simdgroup);
int qys[2], qxs[2];
const device QK* q_rows[2];
const device float* q_scales[2];
device T* out_rows[2];
for (short i = 0; i < 2; i++) {
  const int r = state.coord.y + 8 * i;
  qys[i] = qy0 + r / TQW;
  qxs[i] = qx0 + r % TQW;
  const bool valid = qys[i] < H && qxs[i] < W;
  const int offset = ((batch * HQ + head) * QF * N + qt * N + qys[i] * W + qxs[i]) * D;
  q_rows[i] = valid ? q + offset : nullptr;
  q_scales[i] = q_scale + offset / D;
  out_rows[i] = valid ? out + offset : nullptr;
}
state.load_q(q_rows, q_scales, QK8 ? k_scale[batch * HKV + kv_head] : 1.0f);

const int ylast = min(qy0 + TQH, H) - 1;
const int xlast = min(qx0 + TQW, W) - 1;
const int kv_base = (batch * HKV + kv_head) * P * N * D;
for (int plane = 0; plane < P; plane++) {
  const int video = plane - CP;
  const bool visible = CP < 0 || video < 0 || (qt - TWIN < video && video <= qt);
  if (!visible || !plane_mask[batch * P + plane]) {
    continue;
  }
  const int wh = windows[2 * plane];
  const int ww = windows[2 * plane + 1];
  int top[2], left[2];
  for (short i = 0; i < 2; i++) {
    top[i] = qys[i] - wh / 2;
    left[i] = qxs[i] - ww / 2;
  }
  const int y0 = max(0, qy0 - wh / 2);
  const int x0 = max(0, qx0 - ww / 2);
  const int y1 = min(H, ylast + wh / 2);
  const int x1 = min(W, xlast + ww / 2);
  const int offset = kv_base + plane * N * D;
  state.attend(
      k + offset, v + offset, D, W, y0, x0, y1 - y0, x1 - x0, top, left, wh, ww, scale_log2);
}
state.store(out_rows);
