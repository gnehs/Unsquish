//! RelayVSR inference on MLX.
//!
//! The PyTorch implementation in `inference/` is the reference; every module here is
//! checked against tensors recorded from it (see `tests/`).

pub mod apple;
pub mod checkpoint;
pub mod config;
pub mod error;
pub mod flash;
pub mod int8;
pub mod kernels;
pub mod letterbox;
pub mod nn;
pub mod pipeline;
pub mod tile;
pub mod video;
pub mod wan;

pub use error::{Error, Result};
