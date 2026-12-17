use std::collections::HashMap;
use std::path::Path;

use mlx_rs::{Array, Dtype};
use serde::de::DeserializeOwned;

use crate::config::{FlashConfig, WanConfig};
use crate::error::{Error, Result};

/// Tensors of one safetensors file, consumed by name as modules are built.
pub struct Checkpoint {
    tensors: HashMap<String, Array>,
    metadata: HashMap<String, String>,
}

impl Checkpoint {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let (tensors, metadata) = Array::load_safetensors_with_metadata(path)?;
        Ok(Self { tensors, metadata })
    }

    pub fn metadata(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(String::as_str)
    }

    pub fn take(&mut self, name: &str) -> Result<Array> {
        self.tensors
            .remove(name)
            .ok_or_else(|| Error::Checkpoint(format!("missing tensor {name}")))
    }

    pub fn take_shaped(&mut self, name: &str, shape: &[i32]) -> Result<Array> {
        let tensor = self.take(name)?;
        if tensor.shape() != shape {
            return Err(Error::Checkpoint(format!(
                "{name} has shape {:?}, expected {shape:?}",
                tensor.shape()
            )));
        }
        Ok(tensor)
    }

    /// Names not consumed yet, sorted; a full model load must leave none.
    pub fn remaining(&self) -> Vec<&str> {
        let mut names: Vec<_> = self.tensors.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    pub fn wan_config(&self) -> Result<WanConfig> {
        self.config(&["refvsr-wan-v1", "relayvsr-wan-x2-v1"])
    }

    pub fn flash_config(&self) -> Result<FlashConfig> {
        self.config(&["refvsr-flash-v1", "relayvsr-flash-x2-v1"])
    }

    fn config<T: DeserializeOwned>(&self, formats: &[&str]) -> Result<T> {
        if !self.metadata("format").is_some_and(|f| formats.contains(&f)) {
            return Err(Error::Checkpoint(format!("not a {} checkpoint", formats.join(" or "))));
        }
        let config = self
            .metadata("config")
            .ok_or_else(|| Error::Checkpoint("missing config metadata".into()))?;
        Ok(serde_json::from_str(config)?)
    }

    /// Convert every floating-point tensor to `dtype`, as PyTorch's `module.to(dtype)` does.
    pub fn cast_floats(&mut self, dtype: Dtype) -> Result<()> {
        for tensor in self.tensors.values_mut() {
            if tensor.dtype().is_float() {
                *tensor = tensor.as_dtype(dtype)?;
            }
        }
        Ok(())
    }
}
