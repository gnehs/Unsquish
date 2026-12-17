//! Timestep and prompt conditioning (diffusers `WanTimeTextImageEmbedding`).
//! Streaming uses one timestep, so this runs once per stream.

use mlx_rs::{nn::silu, Array, Dtype};

use crate::checkpoint::Checkpoint;
use crate::config::WanConfig;
use crate::error::Result;
use crate::nn::{gelu_tanh, Linear};

pub struct Conditioning {
    /// `[1, 1, dim]`, for the output modulation.
    pub temb: Array,
    /// `[1, 1, 6, dim]`, for every block's modulation.
    pub timestep_proj: Array,
    /// Projected prompt, `[1, prompt_tokens, dim]`.
    pub text: Array,
}

pub struct ConditionEmbedder {
    freq_dim: usize,
    time_1: Linear,
    time_2: Linear,
    time_proj: Linear,
    text_1: Linear,
    text_2: Linear,
    dim: i32,
}

/// `get_timestep_embedding(flip_sin_to_cos=True, downscale_freq_shift=0)` in float32.
fn sinusoid(timestep: f32, channels: usize) -> Vec<f32> {
    let half = channels / 2;
    let freqs: Vec<f32> = (0..half)
        .map(|i| (-(10_000f32).ln() * i as f32 / half as f32).exp() * timestep)
        .collect();
    freqs.iter().map(|a| a.cos()).chain(freqs.iter().map(|a| a.sin())).collect()
}

impl ConditionEmbedder {
    pub fn load(ckpt: &mut Checkpoint, config: &WanConfig) -> Result<Self> {
        let dim = config.dim();
        let p = "condition_embedder";
        Ok(Self {
            freq_dim: config.freq_dim as usize,
            time_1: Linear::load(ckpt, &format!("{p}.time_embedder.linear_1"), config.freq_dim, dim)?,
            time_2: Linear::load(ckpt, &format!("{p}.time_embedder.linear_2"), dim, dim)?,
            time_proj: Linear::load(ckpt, &format!("{p}.time_proj"), dim, 6 * dim)?,
            text_1: Linear::load(ckpt, &format!("{p}.text_embedder.linear_1"), config.text_dim, dim)?,
            text_2: Linear::load(ckpt, &format!("{p}.text_embedder.linear_2"), dim, dim)?,
            dim,
        })
    }

    pub fn forward(&self, timestep: f32, prompt: &Array, dtype: Dtype) -> Result<Conditioning> {
        let freq = self.freq_dim as i32;
        let t = Array::from_slice(&sinusoid(timestep, self.freq_dim), &[1, 1, freq]).as_dtype(dtype)?;
        let temb = self.time_2.forward(&silu(self.time_1.forward(&t)?)?)?;
        let timestep_proj = self.time_proj.forward(&silu(&temb)?)?.reshape(&[1, 1, 6, self.dim])?;
        let text = self.text_2.forward(&gelu_tanh(&self.text_1.forward(prompt)?)?)?;
        Ok(Conditioning { temb, timestep_proj, text })
    }
}
