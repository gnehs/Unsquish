//! Metal sources of the fused windowed-attention kernels in `kernels/metal`.

pub const HEADER: &str = include_str!("../../../kernels/metal/local_attention.h");
pub const WAN_SPATIAL_ATTENTION: &str = include_str!("../../../kernels/metal/wan_spatial_attention.metal");
pub const FLASH_LOCAL_ATTENTION: &str = include_str!("../../../kernels/metal/flash_local_attention.metal");
