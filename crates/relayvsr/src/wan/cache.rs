use mlx_rs::{ops, Array};

use crate::error::{Error, Result};

/// Ring of normalized, unrotated self-attention K/V for the last `window` keyframes.
pub struct SelfAttentionCache {
    slots: Vec<Option<(Array, Array)>>,
    next_frame: usize,
}

impl SelfAttentionCache {
    pub fn new(window: usize) -> Self {
        Self { slots: vec![None; window], next_frame: 0 }
    }

    /// A cache that has already seen `next_frame` frames, given its filled slots in slot order.
    pub fn from_slots(window: usize, filled: Vec<(Array, Array)>, next_frame: usize) -> Result<Self> {
        if filled.len() != next_frame.min(window) {
            return Err(Error::Shape("slot count disagrees with next_frame".into()));
        }
        let mut cache = Self::new(window);
        for (slot, kv) in filled.into_iter().enumerate() {
            cache.slots[slot] = Some(kv);
        }
        cache.next_frame = next_frame;
        Ok(cache)
    }

    pub fn next_frame(&self) -> usize {
        self.next_frame
    }

    /// Store this frame's K/V `[B, tokens, heads, D]`; returns all valid K/V in slot order.
    pub fn update(&mut self, key: Array, value: Array) -> Result<(Array, Array)> {
        let window = self.slots.len();
        let frame = self.next_frame;
        self.slots[frame % window] = Some((key, value));
        self.next_frame += 1;
        let valid = &self.slots[..(frame + 1).min(window)];
        let keys: Vec<&Array> = valid.iter().map(|s| &s.as_ref().unwrap().0).collect();
        let values: Vec<&Array> = valid.iter().map(|s| &s.as_ref().unwrap().1).collect();
        Ok((ops::concatenate(&keys, 1)?, ops::concatenate(&values, 1)?))
    }
}
