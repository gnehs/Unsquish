//! One Wan transformer block in streaming inference: windowed self-attention over the
//! keyframe KV cache, cross-attention to the cached prompt, and the feed-forward,
//! each modulated by the timestep embedding. Dtype handling follows the PyTorch block:
//! norms and modulation in float32, projections in the model dtype.

use mlx_rs::{fast, Array, Dtype};

use crate::checkpoint::Checkpoint;
use crate::config::WanConfig;
use crate::error::Result;
use crate::kernels::gated_residual;
use crate::nn::{gelu_tanh, Fp32LayerNorm, Linear, RmsNorm};
use crate::wan::cache::SelfAttentionCache;
use crate::wan::model::Precision;
use crate::wan::rope::apply_rotary;
use crate::wan::window_attention::WindowPlan;

/// Rotary tables for the current query frame and for every valid cache slot.
pub struct StreamingRope {
    pub query: (Array, Array),
    pub key: (Array, Array),
}

struct Attention {
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
    norm_q: RmsNorm,
    norm_k: RmsNorm,
    heads: i32,
}

impl Attention {
    fn load(ckpt: &mut Checkpoint, prefix: &str, config: &WanConfig) -> Result<Self> {
        let dim = config.dim();
        let linear = |ckpt: &mut Checkpoint, name| Linear::load(ckpt, &format!("{prefix}.{name}"), dim, dim);
        Ok(Self {
            to_q: linear(ckpt, "to_q")?,
            to_k: linear(ckpt, "to_k")?,
            to_v: linear(ckpt, "to_v")?,
            to_out: linear(ckpt, "to_out.0")?,
            norm_q: RmsNorm::load(ckpt, &format!("{prefix}.norm_q"), dim, config.eps)?,
            norm_k: RmsNorm::load(ckpt, &format!("{prefix}.norm_k"), dim, config.eps)?,
            heads: config.num_attention_heads,
        })
    }

    fn split_heads(&self, x: &Array) -> Result<Array> {
        let s = x.shape();
        Ok(x.reshape(&[s[0], s[1], self.heads, -1])?)
    }

    fn merge_heads(x: &Array) -> Result<Array> {
        let s = x.shape();
        Ok(x.reshape(&[s[0], s[1], -1])?)
    }

    fn query(&self, x: &Array) -> Result<Array> {
        self.split_heads(&self.norm_q.forward(&self.to_q.forward(x)?)?)
    }

    /// Normalized K and V for `x` (the keyframe tokens or the prompt).
    fn key_value(&self, x: &Array) -> Result<(Array, Array)> {
        let key = self.split_heads(&self.norm_k.forward(&self.to_k.forward(x)?)?)?;
        let value = self.split_heads(&self.to_v.forward(x)?)?;
        Ok((key, value))
    }
}

/// `[B, N, heads, D]` attention without a mask.
fn dense_attention(query: &Array, key: &Array, value: &Array) -> Result<Array> {
    let heads_first = |x: &Array| x.transpose_axes(&[0, 2, 1, 3]);
    let scale = (query.shape()[3] as f32).powf(-0.5);
    let out = fast::scaled_dot_product_attention(
        heads_first(query)?, heads_first(key)?, heads_first(value)?, scale, None, None,
    )?;
    Ok(out.transpose_axes(&[0, 2, 1, 3])?)
}

pub struct WanBlock {
    norm1: Fp32LayerNorm,
    attn1: Attention,
    norm2: Option<Fp32LayerNorm>,
    attn2: Attention,
    norm3: Fp32LayerNorm,
    ffn_in: Linear,
    ffn_out: Linear,
    scale_shift_table: Array,
}

impl WanBlock {
    /// At [`Precision::Int8`] every per-token projection runs as an
    /// [`Int8Linear`](crate::int8::Int8Linear); the prompt's cross K/V, computed once per
    /// stream, stay in the model dtype.
    pub fn load(ckpt: &mut Checkpoint, prefix: &str, config: &WanConfig, precision: Precision) -> Result<Self> {
        let dim = config.dim();
        let norm2 = if config.cross_attn_norm {
            Some(Fp32LayerNorm::load(ckpt, &format!("{prefix}.norm2"), dim, config.eps)?)
        } else {
            None
        };
        let mut block = Self {
            norm1: Fp32LayerNorm::plain(config.eps),
            attn1: Attention::load(ckpt, &format!("{prefix}.attn1"), config)?,
            norm2,
            attn2: Attention::load(ckpt, &format!("{prefix}.attn2"), config)?,
            norm3: Fp32LayerNorm::plain(config.eps),
            ffn_in: Linear::load(ckpt, &format!("{prefix}.ffn.net.0.proj"), dim, config.ffn_dim)?,
            ffn_out: Linear::load(ckpt, &format!("{prefix}.ffn.net.2"), config.ffn_dim, dim)?,
            scale_shift_table: ckpt
                .take_shaped(&format!("{prefix}.scale_shift_table"), &[1, 6, dim])?
                .as_dtype(Dtype::Float32)?,
        };
        if precision == Precision::Int8 {
            for linear in [
                &mut block.attn1.to_q,
                &mut block.attn1.to_k,
                &mut block.attn1.to_v,
                &mut block.attn1.to_out,
                &mut block.attn2.to_q,
                &mut block.attn2.to_out,
                &mut block.ffn_in,
                &mut block.ffn_out,
            ] {
                linear.quantize_int8()?;
            }
        }
        Ok(block)
    }

    /// Prompt K/V for cross-attention, computed once per stream.
    pub fn cross_attention_kv(&self, prompt: &Array) -> Result<(Array, Array)> {
        self.attn2.key_value(prompt)
    }

    /// `hidden` `[B, N, dim]` in the model dtype; `temb` `[B, N, 6, dim]`.
    pub fn forward(
        &self,
        hidden: &Array,
        temb: &Array,
        rope: &StreamingRope,
        window: Option<&WindowPlan>,
        cache: &mut SelfAttentionCache,
        cross_kv: &(Array, Array),
    ) -> Result<Array> {
        let modulation = self.scale_shift_table.expand_dims(0)?.add(&temb.as_dtype(Dtype::Float32)?)?;
        let parts = modulation.split_equal(6, 2)?;
        let part = |i: usize| parts[i].squeeze_axes(&[2]);
        let (shift, scale, gate) = (part(0)?, part(1)?, part(2)?);
        let (c_shift, c_scale, c_gate) = (part(3)?, part(4)?, part(5)?);

        // Self-attention over this frame and the cached keyframes.
        let x = self.norm1.forward_modulated(hidden, Some((&scale, &shift)))?;
        let query = self.attn1.query(&x)?;
        let (key, value) = self.attn1.key_value(&x)?;
        let (key, value) = cache.update(key, value)?;
        let query = apply_rotary(&query, &rope.query.0, &rope.query.1)?;
        let key = apply_rotary(&key, &rope.key.0, &rope.key.1)?;
        let attended = match window {
            Some(plan) => plan.attend(&query, &key, &value)?,
            None => dense_attention(&query, &key, &value)?,
        };
        let attended = self.attn1.to_out.forward(&Attention::merge_heads(&attended)?)?;
        let hidden = gated_residual(hidden, &attended, &gate)?;

        // Cross-attention to the prompt.
        let x = match &self.norm2 {
            Some(norm) => norm.forward_modulated(&hidden, None)?,
            None => hidden.clone(),
        };
        let attended = dense_attention(&self.attn2.query(&x)?, &cross_kv.0, &cross_kv.1)?;
        let hidden = hidden.add(&self.attn2.to_out.forward(&Attention::merge_heads(&attended)?)?)?;

        // Feed-forward with tanh GELU.
        let x = self.norm3.forward_modulated(&hidden, Some((&c_scale, &c_shift)))?;
        let inner = gelu_tanh(&self.ffn_in.forward(&x)?)?;
        gated_residual(&hidden, &self.ffn_out.forward(&inner)?, &c_gate)
    }
}
