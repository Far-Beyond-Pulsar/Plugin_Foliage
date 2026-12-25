//! The device the unit tests make buffers and pipelines on.

/// A device that does nothing, with room for the storage buffers the stored passes bind in one stage
/// (the default limit is 8; the engine's device asks for the adapter's).
pub(crate) fn noop() -> (wgpu::Device, wgpu::Queue) {
    wgpu::Device::noop(&wgpu::DeviceDescriptor {
        required_limits: wgpu::Limits {
            max_storage_buffers_per_shader_stage: 32,
            ..Default::default()
        },
        ..Default::default()
    })
}
