use mlx_rs::error::{Exception, IoError};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Mlx(#[from] Exception),
    #[error(transparent)]
    Io(#[from] IoError),
    #[error("invalid config: {0}")]
    Config(#[from] serde_json::Error),
    #[error("checkpoint: {0}")]
    Checkpoint(String),
    #[error("shape: {0}")]
    Shape(String),
    #[error("GPU: {0}")]
    Gpu(String),
    #[error("video: {0}")]
    Video(String),
    #[error(transparent)]
    System(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
