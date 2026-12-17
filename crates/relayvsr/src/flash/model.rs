//! `FlashVSRConditionNet` in streaming inference with prepared endpoint conditions.

use mlx_rs::nn::silu;
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{ops, Array, Dtype};

use crate::checkpoint::Checkpoint;
use crate::config::{FlashConfig, FlashVariant};
use crate::error::{Error, Result};
use crate::int8::Precision;
use crate::flash::attention::LocalAttention;
use crate::flash::rope::{PlaneRope, HEAD_DIM};
use crate::nn::{Conv2d, Linear, RmsNorm};

/// Each token's residual covers `PIXEL_SHUFFLE` output pixels along each axis, at either scale.
const PIXEL_SHUFFLE: i32 = 16;

struct Block {
    attention_norm: RmsNorm,
    query: Linear,
    key: Linear,
    value: Linear,
    condition_key: Linear,
    condition_value: Linear,
    key_norm: RmsNorm,
    value_norm: RmsNorm,
    output: Linear,
    feed_forward_norm: RmsNorm,
    gate_up: Linear,
    down: Linear,
    heads: i32,
    kv_heads: i32,
}

/// Unrotated, normalized K/V `[B, kv_heads, tokens, 64]` of one block.
type KeyValue = (Array, Array);

impl Block {
    fn load(ckpt: &mut Checkpoint, prefix: &str, v: FlashVariant, hidden: i32, eps: f32) -> Result<Self> {
        let kv_dim = v.kv_heads * HEAD_DIM;
        let linear = |ckpt: &mut Checkpoint, name: &str, output| {
            Linear::load(ckpt, &format!("{prefix}.attention.{name}"), v.dim, output)
        };
        let norm = |ckpt: &mut Checkpoint, name: &str, dim| RmsNorm::load(ckpt, &format!("{prefix}.{name}"), dim, eps);
        Ok(Self {
            attention_norm: norm(ckpt, "attention_norm", v.dim)?,
            query: linear(ckpt, "query", v.dim)?,
            key: linear(ckpt, "key", kv_dim)?,
            value: linear(ckpt, "value", kv_dim)?,
            condition_key: linear(ckpt, "condition_key", kv_dim)?,
            condition_value: linear(ckpt, "condition_value", kv_dim)?,
            key_norm: norm(ckpt, "attention.key_norm", HEAD_DIM)?,
            value_norm: norm(ckpt, "attention.value_norm", HEAD_DIM)?,
            output: linear(ckpt, "output", v.dim)?,
            feed_forward_norm: norm(ckpt, "feed_forward_norm", v.dim)?,
            gate_up: Linear::load_without_bias(ckpt, &format!("{prefix}.feed_forward.gate_up_proj"), v.dim, 2 * hidden)?,
            down: Linear::load_without_bias(ckpt, &format!("{prefix}.feed_forward.down"), hidden, v.dim)?,
            heads: v.heads,
            kv_heads: v.kv_heads,
        })
    }

    /// `[B, N, heads*64]` to `[B, heads, N, 64]`.
    fn split_heads(x: &Array, heads: i32) -> Result<Array> {
        let s = x.shape();
        Ok(x.reshape(&[s[0], s[1], heads, HEAD_DIM])?.transpose_axes(&[0, 2, 1, 3])?)
    }

    /// Query and this frame's K/V for the normalized hidden states `x`.
    fn project(&self, x: &Array, condition: bool) -> Result<(Array, KeyValue)> {
        let (key, value) = if condition { (&self.condition_key, &self.condition_value) } else { (&self.key, &self.value) };
        let query = Self::split_heads(&self.query.forward(x)?, self.heads)?;
        let key = self.key_norm.forward(&Self::split_heads(&key.forward(x)?, self.kv_heads)?)?;
        let value = self.value_norm.forward(&Self::split_heads(&value.forward(x)?, self.kv_heads)?)?;
        Ok((query, (key, value)))
    }

    /// Residual attention output, then the residual SwiGLU.
    fn finish(&self, hidden: &Array, attended: &Array) -> Result<Array> {
        let s = attended.shape();
        let merged = attended.transpose_axes(&[0, 2, 1, 3])?.reshape(&[s[0], s[2], -1])?;
        let hidden = hidden.add(&self.output.forward(&merged)?)?;
        let gate_up = self.gate_up.forward(&self.feed_forward_norm.forward(&hidden)?)?;
        Ok(hidden.add(&self.down.forward(&crate::kernels::swiglu(&gate_up)?)?)?)
    }
}

pub struct FlashModel {
    config: FlashConfig,
    dtype: Dtype,
    lr_encoder: [Conv2d; 4],
    lr_norm: RmsNorm,
    condition_projection: Conv2d,
    condition_norm: RmsNorm,
    video_type: Array,
    condition_type: Array,
    blocks: Vec<Block>,
    spatial_head: Linear,
    residual_projection: Linear,
    attention: LocalAttention,
}

/// One keyframe latent primed through every block, reusable by the two windows it bounds.
pub struct PreparedCondition {
    pub caches: Vec<KeyValue>,
    grid: (usize, usize),
}

/// One window between two keyframes. `condition` holds rotated keys; `video` the
/// unrotated K/V of up to `window_size - 1` previous frames.
pub struct FlashStream {
    condition: Vec<KeyValue>,
    video: Vec<Option<KeyValue>>,
    grid: (usize, usize),
    /// RoPE of temporal positions `-(window_size - 1)..=0`; the last is the query's.
    ropes: Vec<PlaneRope>,
}

impl FlashModel {
    pub fn load(ckpt: &mut Checkpoint, dtype: Dtype) -> Result<Self> {
        Self::load_with(ckpt, dtype, Precision::for_this_gpu())
    }

    pub fn load_with(ckpt: &mut Checkpoint, dtype: Dtype, precision: Precision) -> Result<Self> {
        precision.check()?;
        let config = ckpt.flash_config()?;
        let s = &config.spatial_attention;
        if config.condition_mode != "endpoints"
            || config.temporal_rope_policy != "current_relative"
            || (s.kind.as_str(), s.boundary.as_str(), s.interval.as_str()) != ("query_centered", "truncated", "half_open")
            || !matches!(config.upscale_factor, 2 | 4)
            || config.window_size < 1
        {
            return Err(Error::Checkpoint("unsupported Flash configuration".into()));
        }
        let v = config
            .variant()
            .filter(|v| v.dim / v.heads == HEAD_DIM)
            .ok_or_else(|| Error::Checkpoint(format!("unsupported Flash variant {}", config.variant)))?;
        ckpt.cast_floats(dtype)?;
        let [c1, c2, c3] = config.encoder_channels;
        let eps = config.norm_eps;
        let hidden = config.hidden_dim(v.dim);
        let blocks = (0..v.depth)
            .map(|i| Block::load(ckpt, &format!("backbone.blocks.{i}"), v, hidden, eps))
            .collect::<Result<_>>()?;
        let pixels = 3 * PIXEL_SHUFFLE * PIXEL_SHUFFLE;
        // Tokens sit every 4 LR pixels at 4x and every 8 at 2x, which adds a third stride-2 conv.
        let third_stride = PIXEL_SHUFFLE / config.upscale_factor / 4;
        let model = Self {
            lr_encoder: [
                Conv2d::load(ckpt, "lr_encoder.layers.0", [c1, 3, 3, 3], 2, 1)?,
                Conv2d::load(ckpt, "lr_encoder.layers.2", [c2, c1, 3, 3], 2, 1)?,
                Conv2d::load(ckpt, "lr_encoder.layers.4", [c3, c2, 3, 3], third_stride, 1)?,
                Conv2d::load(ckpt, "lr_encoder.layers.6", [v.dim, c3, 1, 1], 1, 0)?,
            ],
            lr_norm: RmsNorm::load(ckpt, "lr_encoder.norm", v.dim, eps)?,
            condition_projection: Conv2d::load(
                ckpt,
                "condition_encoder.projection",
                [v.dim, config.condition_channels, 1, 1],
                1,
                0,
            )?,
            condition_norm: RmsNorm::load(ckpt, "condition_encoder.norm", v.dim, eps)?,
            video_type: ckpt.take_shaped("video_type_embedding", &[1, 1, v.dim])?,
            condition_type: ckpt.take_shaped("condition_type_embedding", &[1, 1, v.dim])?,
            blocks,
            spatial_head: Linear::load(ckpt, "spatial_head.0", v.dim, config.spatial_head_dim)?,
            residual_projection: Linear::load(ckpt, "residual_projection", config.spatial_head_dim, pixels)?,
            attention: LocalAttention::new(precision)?,
            dtype,
            config,
        };
        // Only used by a training-time auxiliary head.
        ckpt.take("condition_rgb_projection.weight")?;
        ckpt.take("condition_rgb_projection.bias")?;
        Ok(model)
    }

    pub fn config(&self) -> &FlashConfig {
        &self.config
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// Output size over input size: 2 or 4.
    pub fn scale(&self) -> usize {
        self.config.upscale_factor as usize
    }

    /// LR pixels per token along each axis, which is also the Wan latent's stride.
    pub fn token_stride(&self) -> usize {
        PIXEL_SHUFFLE as usize / self.scale()
    }

    fn rope(&self, temporal: i32, (height, width): (usize, usize)) -> Result<PlaneRope> {
        PlaneRope::new(temporal, height, width, self.config.rope_theta, self.dtype)
    }

    /// Prime the blocks with one Wan latent `[1, h, w, C]` (h, w: the LR size / token stride).
    pub fn prepare_condition(&self, latent: &Array) -> Result<PreparedCondition> {
        let &[b, h, w, _] = latent.shape() else {
            return Err(Error::Shape("condition latent must be [B, h, w, C]".into()));
        };
        let grid = (h as usize, w as usize);
        let tokens = self.condition_projection.forward(&latent.as_dtype(self.dtype)?)?;
        let tokens = tokens.reshape(&[b, h * w, -1])?;
        let mut hidden = self.condition_norm.forward(&tokens)?.add(&self.condition_type)?;
        let rope = self.rope(0, grid)?;
        let window = self.config.spatial_attention.condition_self_window_size;
        let mut caches = vec![];
        for (index, block) in self.blocks.iter().enumerate() {
            let (query, (key, value)) = block.project(&block.attention_norm.forward(&hidden)?, true)?;
            caches.push((key.clone(), value.clone()));
            if index + 1 == self.blocks.len() {
                break; // Later layers would only refine hidden states nothing reads.
            }
            let attended = self.attention.attend(&rope.apply(&query)?, &rope.apply(&key)?, &value, grid, &[window])?;
            hidden = block.finish(&hidden, &attended)?;
        }
        Ok(PreparedCondition { caches, grid })
    }

    /// Start a window between two prepared keyframes. Both conditions sit at temporal
    /// position 0 under the `current_relative` policy, like the query frame.
    pub fn begin_stream(&self, start: &PreparedCondition, end: &PreparedCondition) -> Result<FlashStream> {
        if start.grid != end.grid {
            return Err(Error::Shape("both endpoints must share a grid".into()));
        }
        let grid = start.grid;
        let history = self.config.window_size as i32 - 1;
        let ropes = (-history..=0).map(|t| self.rope(t, grid)).collect::<Result<Vec<_>>>()?;
        let query_rope = ropes.last().unwrap();
        let condition_rope = PlaneRope::concat(&[query_rope, query_rope])?;
        let condition = start
            .caches
            .iter()
            .zip(&end.caches)
            .map(|((sk, sv), (ek, ev))| -> Result<KeyValue> {
                let key = ops::concatenate(&[sk, ek], 2)?;
                Ok((condition_rope.apply(&key)?, ops::concatenate(&[sv, ev], 2)?))
            })
            .collect::<Result<_>>()?;
        Ok(FlashStream { condition, video: vec![None; self.blocks.len()], grid, ropes })
    }

    /// Upscale one LR frame `[1, H, W, 3]` in [-1, 1] (H, W multiples of the token stride)
    /// to `[1, sH, sW, 3]` in the model dtype.
    pub fn decode(&self, stream: &mut FlashStream, lr_frame: &Array) -> Result<Array> {
        let &[_, height, width, 3] = lr_frame.shape() else {
            return Err(Error::Shape("LR frame must be [B, H, W, 3]".into()));
        };
        let stride = self.token_stride();
        let grid = (height as usize / stride, width as usize / stride);
        if !(height as usize).is_multiple_of(stride) || !(width as usize).is_multiple_of(stride) || grid != stream.grid {
            return Err(Error::Shape("LR frame does not match the condition grid".into()));
        }
        let lr_frame = lr_frame.as_dtype(self.dtype)?;
        let mut hidden = self.encode_lr(&lr_frame)?.add(&self.video_type)?;

        let tokens = (grid.0 * grid.1) as i32;
        let previous = stream.video[0].as_ref().map_or(0, |(k, _)| (k.shape()[2] / tokens) as usize);
        let query_rope = stream.ropes.last().unwrap();
        let video_rope = PlaneRope::concat(&stream.ropes[stream.ropes.len() - 1 - previous..].iter().collect::<Vec<_>>())?;
        let sa = &self.config.spatial_attention;
        let mut windows = vec![sa.start_condition_window_size, sa.end_condition_window_size];
        windows.extend(std::iter::repeat_n(sa.video_window_size, previous + 1));
        let keep = (self.config.window_size as i32 - 1) * tokens;

        for ((block, (condition_key, condition_value)), video) in
            self.blocks.iter().zip(&stream.condition).zip(&mut stream.video)
        {
            let (query, (key, value)) = block.project(&block.attention_norm.forward(&hidden)?, false)?;
            let (key, value) = match video.take() {
                Some((k, v)) => (ops::concatenate(&[&k, &key], 2)?, ops::concatenate(&[&v, &value], 2)?),
                None => (key, value),
            };
            let all_keys = ops::concatenate(&[condition_key, &video_rope.apply(&key)?], 2)?;
            let all_values = ops::concatenate(&[condition_value, &value], 2)?;
            let attended = self.attention.attend(&query_rope.apply(&query)?, &all_keys, &all_values, grid, &windows)?;
            hidden = block.finish(&hidden, &attended)?;
            let length = key.shape()[2];
            if keep > 0 {
                let kept = length - keep.min(length)..length;
                *video = Some((key.index((.., .., kept.clone())), value.index((.., .., kept))));
            }
        }
        self.reconstruct(&hidden, &lr_frame)
    }

    /// LR frame to normalized tokens `[B, (H/stride)*(W/stride), dim]`.
    pub fn encode_lr(&self, lr_frame: &Array) -> Result<Array> {
        let [first, second, third, last] = &self.lr_encoder;
        let mut x = lr_frame.clone();
        for conv in [first, second, third] {
            x = silu(conv.forward(&x)?)?;
        }
        let x = last.forward(&x)?;
        let s = x.shape();
        self.lr_norm.forward(&x.reshape(&[s[0], s[1] * s[2], s[3]])?)
    }

    /// Tokens `[B, h*w, dim]` to the bicubic base of `lr_frame` plus the pixel-shuffled residual.
    pub fn reconstruct(&self, hidden: &Array, lr_frame: &Array) -> Result<Array> {
        let pixels = self.residual_projection.forward(&silu(self.spatial_head.forward(hidden)?)?)?;
        crate::kernels::reconstruct(lr_frame, &pixels, self.config.upscale_factor)
    }
}
