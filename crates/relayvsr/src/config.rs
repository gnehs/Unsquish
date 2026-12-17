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
}
