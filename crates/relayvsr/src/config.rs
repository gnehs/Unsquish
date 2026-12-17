use serde::Deserialize;

/// Wan transformer settings, stored as JSON in the checkpoint's `config` metadata.
#[derive(Debug, Clone, Deserialize)]
pub struct WanConfig {
    pub patch_size: [i32; 3],
    pub num_attention_heads: i32,
    pub attention_head_dim: i32,
    pub in_channels: i32,
    pub out_channels: i32,
    pub text_dim: i32,
    pub freq_dim: i32,
    pub ffn_dim: i32,
    pub num_layers: usize,
    pub cross_attn_norm: bool,
    pub qk_norm: String,
    pub eps: f32,
    pub rope_max_seq_len: usize,
    pub lq_proj_hidden_dim1: i32,
    pub lq_proj_hidden_dim2: i32,
    pub num_frames_per_block: i32,
    pub sink_size: i32,
    pub spatial_window_size: Option<[i32; 2]>,
    pub spatial_attention_mode: Option<String>,
    pub temporal_context_frames: usize,
    pub temporal_rope: TemporalRope,
    /// Absent from the 4x checkpoint, which predates it.
    pub upscale_factor: Option<i32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TemporalRope {
    pub policy: String,
    pub training_frames: usize,
}

impl WanConfig {
    pub fn dim(&self) -> i32 {
        self.num_attention_heads * self.attention_head_dim
    }

    pub fn upscale_factor(&self) -> i32 {
        self.upscale_factor.unwrap_or(4)
    }
}

/// Flash decoder settings, stored as JSON in the checkpoint's `config` metadata. The 2x
/// export stores only what differs from `FlashVSRConditionNet`'s defaults.
#[derive(Debug, Clone, Deserialize)]
pub struct FlashConfig {
    #[serde(default = "defaults::condition_channels")]
    pub condition_channels: i32,
    pub condition_mode: String,
    #[serde(default = "defaults::encoder_channels")]
    pub encoder_channels: [i32; 3],
    #[serde(default = "defaults::mlp_ratio")]
    pub mlp_ratio: f64,
    #[serde(default = "defaults::norm_eps")]
    pub norm_eps: f32,
    #[serde(default = "defaults::rope_theta")]
    pub rope_theta: f32,
    pub spatial_attention: FlashSpatialAttention,
    #[serde(default = "defaults::spatial_head_dim")]
    pub spatial_head_dim: i32,
    pub temporal_rope_policy: String,
    pub upscale_factor: i32,
    pub variant: String,
    pub window_size: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FlashSpatialAttention {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default = "defaults::boundary")]
    pub boundary: String,
    #[serde(default = "defaults::interval")]
    pub interval: String,
    pub video_window_size: [i32; 2],
    pub start_condition_window_size: [i32; 2],
    pub end_condition_window_size: [i32; 2],
    pub condition_self_window_size: [i32; 2],
}

/// Transformer sizes of a Flash variant.
#[derive(Debug, Clone, Copy)]
pub struct FlashVariant {
    pub depth: usize,
    pub dim: i32,
    pub heads: i32,
    pub kv_heads: i32,
}

impl FlashConfig {
    pub fn variant(&self) -> Option<FlashVariant> {
        let (depth, dim, heads, kv_heads) = match self.variant.to_uppercase().as_str() {
            "HALFS" => (7, 512, 8, 2),
            "S" => (10, 512, 8, 2),
            "M" => (11, 640, 10, 2),
            "B" => (12, 768, 12, 3),
            "L" => (14, 1024, 16, 4),
            "XL" => (14, 1536, 24, 3),
            _ => return None,
        };
        Some(FlashVariant { depth, dim, heads, kv_heads })
    }

    /// SwiGLU width: `dim * mlp_ratio` rounded up to a multiple of 64.
    pub fn hidden_dim(&self, dim: i32) -> i32 {
        ((dim as f64 * self.mlp_ratio / 64.0).ceil() as i32) * 64
    }
}

mod defaults {
    pub fn condition_channels() -> i32 {
        48
    }
    pub fn encoder_channels() -> [i32; 3] {
        [64, 128, 128]
    }
    pub fn mlp_ratio() -> f64 {
        8.0 / 3.0
    }
    pub fn norm_eps() -> f32 {
        1e-5
    }
    pub fn rope_theta() -> f32 {
        10_000.0
    }
    pub fn spatial_head_dim() -> i32 {
        1024
    }
    pub fn boundary() -> String {
        "truncated".into()
    }
    pub fn interval() -> String {
        "half_open".into()
    }
}
