//! What the software-adapter GPU tests share: a device that is not the machine's GPU, and
//! buffer upload and read back.
//!
//! A test binary has one device, and each file keeps the stages it tests in a `OnceLock`: a
//! software adapter takes on the order of a minute to compile them, and they hold no state (every
//! test makes its own buffers and bind groups).

use std::sync::OnceLock;

use wgpu::util::DeviceExt;

/// The test binary's device on a software adapter, or `None` where the machine has none. With
/// `HELIO_TEST_REAL_ADAPTER` set, on the machine's GPU: how new WGSL is started on it by hand.
pub fn software_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    static DEVICE: OnceLock<Option<(wgpu::Device, wgpu::Queue)>> = OnceLock::new();
    DEVICE.get_or_init(make_device).clone()
}

fn make_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let real = std::env::var_os("HELIO_TEST_REAL_ADAPTER").is_some();
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: if real {
            wgpu::PowerPreference::HighPerformance
        } else {
            wgpu::PowerPreference::LowPower
        },
        force_fallback_adapter: !real,
        compatible_surface: None,
        ..Default::default()
    }))
    .ok()?;
    eprintln!("GPU tests on {}", adapter.get_info().name);
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()
}

/// A storage buffer holding `rows`.
pub fn upload<T: bytemuck::Pod>(device: &wgpu::Device, label: &str, rows: &[T]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(rows),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
    })
}

/// The first `bytes` of `buffer` (which needs `COPY_SRC`).
pub fn read(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    bytes: u64,
) -> Vec<u8> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, bytes);
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |result| result.expect("maps"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("polls");
    let data = staging
        .slice(..)
        .get_mapped_range()
        .expect("range")
        .to_vec();
    data
}
