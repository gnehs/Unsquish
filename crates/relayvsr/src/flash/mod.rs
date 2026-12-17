//! Flash decoder: upscales every LR frame 4x, attending to the two Wan keyframe latents
//! that bracket it and to the previous frame.

pub mod attention;
pub mod model;
pub mod rope;
