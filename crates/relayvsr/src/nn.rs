//! Layers shared by the Wan and Flash models, with PyTorch weight layouts.

use mlx_rs::{fast, ops, Array, Dtype};

use crate::checkpoint::Checkpoint;
use crate::error::Result;
use crate::int8::Int8Linear;

/// `torch.nn.Linear`: weight `[out, in]`, optional bias `[out]`.
pub struct Linear(Weights);

enum Weights {
    Dense { weight_t: Array, bias: Option<Array> },
    Int8(Int8Linear),
}

impl Linear {
    pub fn load(ckpt: &mut Checkpoint, prefix: &str, input: i32, output: i32) -> Result<Self> {
        let weight = ckpt.take_shaped(&format!("{prefix}.weight"), &[output, input])?;
        let bias = ckpt.take_shaped(&format!("{prefix}.bias"), &[output])?;
        Ok(Self(Weights::Dense { weight_t: weight.t(), bias: Some(bias) }))
    }

    pub fn load_without_bias(ckpt: &mut Checkpoint, prefix: &str, input: i32, output: i32) -> Result<Self> {
        let weight = ckpt.take_shaped(&format!("{prefix}.weight"), &[output, input])?;
        Ok(Self(Weights::Dense { weight_t: weight.t(), bias: None }))
    }

    /// Switch to int8 weights and activations, see [`Int8Linear`].
    pub fn quantize_int8(&mut self) -> Result<()> {
        if let Weights::Dense { weight_t, bias } = &self.0 {
            let weight = weight_t.t();
            let bias = match bias {
                Some(bias) => bias.clone(),
                None => ops::zeros_dtype(&[weight.shape()[0]], weight.dtype())?,
            };
            self.0 = Weights::Int8(Int8Linear::new(&weight, bias)?);
        }
        Ok(())
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        Ok(match &self.0 {
            Weights::Dense { weight_t, bias: Some(bias) } => ops::addmm(bias, x, weight_t, None, None)?,
            Weights::Dense { weight_t, bias: None } => ops::matmul(x, weight_t)?,
            Weights::Int8(linear) => linear.forward(x)?,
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

    /// Normalize, then apply `y * (1 + scale) + shift` if given, all in float32, and return
    /// `x`'s dtype: one fused kernel.
    pub fn forward_modulated(&self, x: &Array, modulation: Option<(&Array, &Array)>) -> Result<Array> {
        let affine = self.affine.as_ref().map(|(w, b)| (w, b));
        crate::kernels::layer_norm(x, self.eps, affine, modulation)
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

/// `torch.nn.Conv2d` on NHWC input; the PyTorch `[out, in, kh, kw]` weight is stored as MLX's
/// `[out, kh, kw, in]`. A Conv3d whose temporal kernel is 1 loads through [`Conv2d::load_3d`].
pub struct Conv2d {
    weight: Array,
    bias: Array,
    stride: i32,
    padding: i32,
}

impl Conv2d {
    pub fn load(
        ckpt: &mut Checkpoint,
        prefix: &str,
        shape: [i32; 4],
        stride: i32,
        padding: i32,
    ) -> Result<Self> {
        let weight = ckpt.take_shaped(&format!("{prefix}.weight"), &shape)?;
        Self::from_torch(ckpt, prefix, weight, stride, padding)
    }

    pub fn load_3d(ckpt: &mut Checkpoint, prefix: &str, shape: [i32; 4], stride: i32) -> Result<Self> {
        let [out, input, kh, kw] = shape;
        let weight = ckpt.take_shaped(&format!("{prefix}.weight"), &[out, input, 1, kh, kw])?;
        Self::from_torch(ckpt, prefix, weight.reshape(&shape)?, stride, 0)
    }

    fn from_torch(ckpt: &mut Checkpoint, prefix: &str, weight: Array, stride: i32, padding: i32) -> Result<Self> {
        let out = weight.shape()[0];
        Ok(Self {
            weight: weight.transpose_axes(&[0, 2, 3, 1])?,
            bias: ckpt.take_shaped(&format!("{prefix}.bias"), &[out])?,
            stride,
            padding,
        })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let s = (self.stride, self.stride);
        let p = (self.padding, self.padding);
        Ok(ops::conv2d(x, &self.weight, s, p, None, None)?.add(&self.bias)?)
    }
}

/// `nn.GELU(approximate="tanh")`, evaluated in float32 like PyTorch's half-precision kernels.
pub fn gelu_tanh(x: &Array) -> Result<Array> {
    crate::kernels::gelu_tanh(x)
}
