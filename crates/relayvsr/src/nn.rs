//! Layers shared by the Wan and Flash models, with PyTorch weight layouts.

use mlx_rs::{fast, ops, Array, Dtype};

use crate::checkpoint::Checkpoint;
use crate::error::Result;

/// `torch.nn.Linear`: weight `[out, in]`, optional bias `[out]`.
pub struct Linear {
    weight_t: Array,
    bias: Option<Array>,
}

impl Linear {
    pub fn load(ckpt: &mut Checkpoint, prefix: &str, input: i32, output: i32) -> Result<Self> {
        let weight = ckpt.take_shaped(&format!("{prefix}.weight"), &[output, input])?;
        let bias = ckpt.take_shaped(&format!("{prefix}.bias"), &[output])?;
        Ok(Self { weight_t: weight.t(), bias: Some(bias) })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        Ok(match &self.bias {
            Some(bias) => ops::addmm(bias, x, &self.weight_t, None, None)?,
            None => ops::matmul(x, &self.weight_t)?,
        })
    }
}

/// `torch.nn.RMSNorm` with an affine weight.
pub struct RmsNorm {
    weight: Array,
    eps: f32,
}

impl RmsNorm {
    pub fn load(ckpt: &mut Checkpoint, prefix: &str, dim: i32, eps: f32) -> Result<Self> {
        Ok(Self { weight: ckpt.take_shaped(&format!("{prefix}.weight"), &[dim])?, eps })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        Ok(fast::rms_norm(x, Some(&self.weight), self.eps)?)
    }
}

/// diffusers `FP32LayerNorm`: normalizes in float32 and returns float32.
pub struct Fp32LayerNorm {
    affine: Option<(Array, Array)>,
    eps: f32,
}

impl Fp32LayerNorm {
    pub fn plain(eps: f32) -> Self {
        Self { affine: None, eps }
    }

    pub fn load(ckpt: &mut Checkpoint, prefix: &str, dim: i32, eps: f32) -> Result<Self> {
        let weight = ckpt.take_shaped(&format!("{prefix}.weight"), &[dim])?.as_dtype(Dtype::Float32)?;
        let bias = ckpt.take_shaped(&format!("{prefix}.bias"), &[dim])?.as_dtype(Dtype::Float32)?;
        Ok(Self { affine: Some((weight, bias)), eps })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let x = x.as_dtype(Dtype::Float32)?;
        let (weight, bias) = match &self.affine {
            Some((w, b)) => (Some(w), Some(b)),
            None => (None, None),
        };
        Ok(fast::layer_norm(&x, weight, bias, self.eps)?)
    }
}
