//! `LQ4xProj`: embeds the bilinearly upsampled low-quality frame into Wan tokens.

use mlx_rs::{fast, nn::silu, Array, Dtype};

use crate::checkpoint::Checkpoint;
use crate::config::WanConfig;
use crate::error::{Error, Result};
use crate::nn::{Conv2d, Linear};

const UNSHUFFLE: i32 = 16;

/// `RMSNorm2d`: channel RMS norm in float32, back to the input dtype.
struct ChannelRmsNorm {
    weight: Array,
}

impl ChannelRmsNorm {
    fn load(ckpt: &mut Checkpoint, prefix: &str, dim: i32) -> Result<Self> {
        let weight = ckpt.take_shaped(&format!("{prefix}.weight"), &[dim, 1, 1])?;
        Ok(Self { weight: weight.reshape(&[dim])?.as_dtype(Dtype::Float32)? })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let normed = fast::rms_norm(x.as_dtype(Dtype::Float32)?, Some(&self.weight), 1e-6)?;
        Ok(normed.as_dtype(x.dtype())?)
    }
}

pub struct LqProjection {
    conv1: Conv2d,
    norm1: ChannelRmsNorm,
    conv2: Conv2d,
    norm2: ChannelRmsNorm,
    out_proj: Linear,
}

impl LqProjection {
    pub fn load(ckpt: &mut Checkpoint, config: &WanConfig) -> Result<Self> {
        let patch = 3 * UNSHUFFLE * UNSHUFFLE;
        let (h1, h2) = (config.lq_proj_hidden_dim1, config.lq_proj_hidden_dim2);
        Ok(Self {
            conv1: Conv2d::load(ckpt, "lq_proj.conv1", [h1, patch, 1, 1], 1, 0)?,
            norm1: ChannelRmsNorm::load(ckpt, "lq_proj.norm1", h1)?,
            conv2: Conv2d::load(ckpt, "lq_proj.conv2", [h2, h1, 3, 3], 2, 1)?,
            norm2: ChannelRmsNorm::load(ckpt, "lq_proj.norm2", h2)?,
            out_proj: Linear::load(ckpt, "lq_proj.out_proj", h2, config.dim())?,
        })
    }

    /// `frame` `[B, H, W, 3]` in [-1, 1]; returns `[B, (H/32)*(W/32), dim]`.
    pub fn forward(&self, frame: &Array) -> Result<Array> {
        let [b, h, w, c] = frame.shape() else {
            return Err(Error::Shape("LQ frame must be [B, H, W, 3]".into()));
        };
        let (b, h, w, c) = (*b, *h, *w, *c);
        if h % (2 * UNSHUFFLE) != 0 || w % (2 * UNSHUFFLE) != 0 {
            return Err(Error::Shape(format!("LQ frame {h}x{w} must be a multiple of 32")));
        }
        let (gh, gw) = (h / UNSHUFFLE, w / UNSHUFFLE);
        // Pixel unshuffle with PyTorch's channel order: (c, ph, pw).
        let x = frame
            .reshape(&[b, gh, UNSHUFFLE, gw, UNSHUFFLE, c])?
            .transpose_axes(&[0, 1, 3, 5, 2, 4])?
            .reshape(&[b, gh, gw, c * UNSHUFFLE * UNSHUFFLE])?;
        let x = silu(self.norm1.forward(&self.conv1.forward(&x)?)?)?;
        let x = silu(self.norm2.forward(&self.conv2.forward(&x)?)?)?;
        let channels = x.shape()[3];
        self.out_proj.forward(&x.reshape(&[b, -1, channels])?)
    }
}
