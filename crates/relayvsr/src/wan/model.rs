//! The Wan transformer in one-frame streaming mode: one latent keyframe per call, with
//! the previous keyframes' self-attention K/V kept in per-block ring caches.

use std::collections::hash_map::{Entry, HashMap};

use mlx_rs::{Array, Dtype};

use crate::checkpoint::Checkpoint;
use crate::config::WanConfig;
use crate::error::{Error, Result};
use crate::nn::{Conv2d, Fp32LayerNorm, Linear};
use crate::wan::block::{StreamingRope, WanBlock};
use crate::wan::cache::SelfAttentionCache;
use crate::wan::embedding::{ConditionEmbedder, Conditioning};
use crate::wan::lq_proj::LqProjection;
use crate::wan::rope::{streaming_positions, RopeTables};
use crate::wan::window_attention::{SpatialSpec, WindowPlan};

/// How the transformer blocks run their per-token projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// The checkpoint's bfloat16 weights, as PyTorch runs them.
    Bf16,
    /// [`Int8Linear`](crate::int8::Int8Linear): about 25% faster blocks and 4 GiB less
    /// memory. The output stays as close to PyTorch's as the bfloat16 path's.
    Int8,
}

pub struct WanModel {
    config: WanConfig,
    patch_embedding: Conv2d,
    lq_proj: LqProjection,
    condition_embedder: ConditionEmbedder,
    blocks: Vec<WanBlock>,
    norm_out: Fp32LayerNorm,
    proj_out: Linear,
    scale_shift_table: Array,
    prompt: Array,
    rope: RopeTables,
}

/// Everything that persists between keyframes of one video.
pub struct WanStream {
    conditioning: Conditioning,
    cross_kv: Vec<(Array, Array)>,
    caches: Vec<SelfAttentionCache>,
    frame: usize,
    grid: Option<(usize, usize)>,
    /// Window plans by number of valid cache frames; `None` when the window covers the grid.
    plans: HashMap<usize, Option<WindowPlan>>,
}

impl WanModel {
    pub fn load(ckpt: &mut Checkpoint) -> Result<Self> {
        Self::load_with(ckpt, Precision::Int8)
    }

    pub fn load_with(ckpt: &mut Checkpoint, precision: Precision) -> Result<Self> {
        let config = ckpt.wan_config()?;
        // The 2x export keeps its input projection in float32; PyTorch runs it in bfloat16.
        ckpt.cast_floats(Dtype::Bfloat16)?;
        let dim = config.dim();
        let [pt, ph, pw] = config.patch_size;
        if pt != 1 || ph != pw {
            return Err(Error::Shape("streaming needs patch_size [1, p, p]".into()));
        }
        let blocks = (0..config.num_layers)
            .map(|i| WanBlock::load(ckpt, &format!("blocks.{i}"), &config, precision))
            .collect::<Result<_>>()?;
        let out = config.out_channels * ph * pw;
        let model = Self {
            patch_embedding: Conv2d::load_3d(ckpt, "patch_embedding", [dim, config.in_channels, ph, pw], ph)?,
            lq_proj: LqProjection::load(ckpt, &config)?,
            condition_embedder: ConditionEmbedder::load(ckpt, &config)?,
            blocks,
            norm_out: Fp32LayerNorm::plain(config.eps),
            proj_out: Linear::load(ckpt, "proj_out", dim, out)?,
            scale_shift_table: ckpt.take_shaped("scale_shift_table", &[1, 2, dim])?.expand_dims(0)?,
            prompt: ckpt.take("prompt_embeds")?,
            rope: RopeTables::new(config.attention_head_dim as usize, config.rope_max_seq_len),
            config,
        };
        Ok(model)
    }

    pub fn config(&self) -> &WanConfig {
        &self.config
    }

    /// Precompute the conditioning for the model's single timestep and the built-in prompt.
    pub fn stream(&self, timestep: f32) -> Result<WanStream> {
        let conditioning = self.condition_embedder.forward(timestep, &self.prompt, self.prompt.dtype())?;
        let cross_kv = self
            .blocks
            .iter()
            .map(|b| b.cross_attention_kv(&conditioning.text))
            .collect::<Result<_>>()?;
        let window = self.config.temporal_context_frames;
        Ok(WanStream {
            conditioning,
            cross_kv,
            caches: self.blocks.iter().map(|_| SelfAttentionCache::new(window)).collect(),
            frame: 0,
            grid: None,
            plans: HashMap::new(),
        })
    }

    /// Predict the flow for one noisy latent frame `[1, h, w, C]` given the LQ frame
    /// `[1, 16h, 16w, 3]` (bilinearly upsampled, in [-1, 1]). Returns `[1, h, w, C]` in the
    /// model dtype.
    pub fn forward(&self, stream: &mut WanStream, latent: &Array, lq_frame: &Array) -> Result<Array> {
        let p = self.config.patch_size[1] as usize;
        let &[b, h, w, _] = latent.shape() else {
            return Err(Error::Shape("latent must be [B, h, w, C]".into()));
        };
        let (gh, gw) = (h as usize / p, w as usize / p);
        if *stream.grid.get_or_insert((gh, gw)) != (gh, gw) {
            return Err(Error::Shape("the token grid must stay constant within a stream".into()));
        }
        let dtype = self.prompt.dtype();
        let window = self.config.temporal_context_frames;
        let (query_pos, key_pos) =
            streaming_positions(stream.frame, window, self.config.temporal_rope.training_frames);
        let rope = StreamingRope {
            query: self.rope.for_positions(gh, gw, &[query_pos])?,
            key: self.rope.for_positions(gh, gw, &key_pos)?,
        };
        let valid = key_pos.len();
        let plan = match stream.plans.entry(valid) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(self.window_plan(gh, gw, valid)?),
        }
        .as_ref();

        let tokens = self.patch_embedding.forward(&latent.as_dtype(dtype)?)?;
        let dim = tokens.shape()[3];
        // A float32 LQ frame would make the projection, and through the residual stream every
        // block and the K/V cache, run in float32: twice the memory and about twice the time.
        let lq = self.lq_proj.forward(&lq_frame.as_dtype(dtype)?)?;
        let mut hidden = tokens.reshape(&[b, -1, dim])?.add(&lq)?;
        let temb = &stream.conditioning.timestep_proj;
        for ((block, cache), cross_kv) in self.blocks.iter().zip(&mut stream.caches).zip(&stream.cross_kv) {
            hidden = block.forward(&hidden, temb, &rope, plan, cache, cross_kv)?;
        }
        stream.frame += 1;

        let modulation = self.scale_shift_table.add(&stream.conditioning.temb.expand_dims(2)?)?;
        let parts = modulation.as_dtype(Dtype::Float32)?.split_equal(2, 2)?;
        let (shift, scale) = (parts[0].squeeze_axes(&[2])?, parts[1].squeeze_axes(&[2])?);
        let hidden = self
            .norm_out
            .forward(&hidden)?
            .multiply(&scale.add(Array::from_f32(1.0))?)?
            .add(&shift)?
            .as_dtype(dtype)?;
        let out = self.proj_out.forward(&hidden)?;
        let channels = self.config.out_channels;
        let (gh, gw, p) = (gh as i32, gw as i32, p as i32);
        Ok(out
            .reshape(&[b, gh, gw, p, p, channels])?
            .transpose_axes(&[0, 1, 3, 2, 4, 5])?
            .reshape(&[b, gh * p, gw * p, channels])?)
    }

    fn window_plan(&self, height: usize, width: usize, valid: usize) -> Result<Option<WindowPlan>> {
        let Some([wh, ww]) = self.config.spatial_window_size else { return Ok(None) };
        let (wh, ww) = (wh as usize, ww as usize);
        if wh >= height && ww >= width {
            return Ok(None);
        }
        Ok(Some(WindowPlan::new(SpatialSpec {
            frames: 1,
            height,
            width,
            window_height: wh,
            window_width: ww,
            temporal_window: self.config.temporal_context_frames,
            key_frames: valid,
            query_frame_offset: valid - 1,
            key_frame_offset: 0,
        })?))
    }
}

impl WanStream {
    pub fn frame(&self) -> usize {
        self.frame
    }

    pub fn conditioning(&self) -> &Conditioning {
        &self.conditioning
    }

    pub fn cross_kv(&self, block: usize) -> &(Array, Array) {
        &self.cross_kv[block]
    }
}

/// One Euler step of the flow-matching scheduler from `sigma` to `sigma_next`, in float32.
pub fn euler_step(sample: &Array, flow: &Array, sigma: f32, sigma_next: f32) -> Result<Array> {
    let dt = Array::from_f32(sigma_next - sigma);
    Ok(sample.as_dtype(Dtype::Float32)?.add(&flow.as_dtype(Dtype::Float32)?.multiply(&dt)?)?)
}
