//! GPU backend: wgpu device management and compute pipelines (iteration, coloring, post).
//!
//! A [`GpuContext`] is either created headless (CLI, tests) or wraps the device that the GUI
//! (eframe) created. Both paths use [`select_adapter`] and [`device_descriptor`], so the GUI
//! and the CLI run on the same adapter with the same features and limits.
//!
//! See `documentation/architecture.md` §4.

use std::fmt;

pub use wgpu;

/// Errors while setting up the GPU.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    #[error("no usable GPU adapter found")]
    NoAdapter,
    #[error("failed to create GPU device: {0}")]
    Device(#[from] wgpu::RequestDeviceError),
}

/// Optional GPU features the renderer takes advantage of when present.
pub const WANTED_FEATURES: wgpu::Features = wgpu::Features::SHADER_F64
    .union(wgpu::Features::SHADER_F16)
    .union(wgpu::Features::SUBGROUP)
    .union(wgpu::Features::TIMESTAMP_QUERY);

const WANTED_LIST: [wgpu::Features; 4] = [
    wgpu::Features::SHADER_F64,
    wgpu::Features::SHADER_F16,
    wgpu::Features::SUBGROUP,
    wgpu::Features::TIMESTAMP_QUERY,
];

/// Creates a wgpu instance. `WGPU_BACKEND` etc. environment variables are honored.
pub fn create_instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env())
}

/// Ranking key for adapters, higher is better.
///
/// Order: device type (discrete GPU first), then backend (Vulkan/Metal expose the most
/// compute features; with wgpu 30 on Windows only Vulkan offers f64/f16/subgroups), then the
/// number of [`WANTED_FEATURES`] supported.
pub fn adapter_score(
    device_type: wgpu::DeviceType,
    backend: wgpu::Backend,
    features: wgpu::Features,
) -> (u8, u8, usize) {
    let device = match device_type {
        wgpu::DeviceType::DiscreteGpu => 4,
        wgpu::DeviceType::IntegratedGpu => 3,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Other => 1,
        wgpu::DeviceType::Cpu => 0,
    };
    let backend = match backend {
        wgpu::Backend::Vulkan | wgpu::Backend::Metal => 3,
        wgpu::Backend::Dx12 => 2,
        wgpu::Backend::Gl | wgpu::Backend::BrowserWebGpu => 1,
        _ => 0,
    };
    let features = WANTED_LIST
        .iter()
        .filter(|&&f| features.contains(f))
        .count();
    (device, backend, features)
}

/// Picks the best adapter, optionally requiring that it can present to `surface`.
pub fn select_adapter(
    adapters: &[wgpu::Adapter],
    surface: Option<&wgpu::Surface<'_>>,
) -> Option<wgpu::Adapter> {
    adapters
        .iter()
        .filter(|a| surface.is_none_or(|s| a.is_surface_supported(s)))
        .max_by_key(|a| {
            let info = a.get_info();
            adapter_score(info.device_type, info.backend, a.features())
        })
        .cloned()
}

/// Device settings: the adapter's full limits (large reference-orbit and raw-field buffers)
/// and every [`WANTED_FEATURES`] entry it supports.
pub fn device_descriptor(adapter: &wgpu::Adapter) -> wgpu::DeviceDescriptor<'static> {
    wgpu::DeviceDescriptor {
        label: Some("mellow device"),
        required_features: adapter.features() & WANTED_FEATURES,
        required_limits: adapter.limits(),
        ..Default::default()
    }
}

/// What an adapter offers that matters for fractal rendering.
#[derive(Debug, Clone)]
pub struct AdapterReport {
    pub info: wgpu::AdapterInfo,
    pub features: wgpu::Features,
    pub limits: wgpu::Limits,
}

impl AdapterReport {
    pub fn of(adapter: &wgpu::Adapter) -> Self {
        Self {
            info: adapter.get_info(),
            features: adapter.features(),
            limits: adapter.limits(),
        }
    }
}

impl fmt::Display for AdapterReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let i = &self.info;
        let has = |feat| {
            if self.features.contains(feat) {
                "yes"
            } else {
                "no"
            }
        };
        let mib = |bytes: u64| bytes / (1024 * 1024);
        writeln!(f, "{} ({:?}, {:?})", i.name, i.backend, i.device_type)?;
        writeln!(f, "  driver:              {} {}", i.driver, i.driver_info)?;
        writeln!(
            f,
            "  shader f64:          {}",
            has(wgpu::Features::SHADER_F64)
        )?;
        writeln!(
            f,
            "  shader f16:          {}",
            has(wgpu::Features::SHADER_F16)
        )?;
        writeln!(
            f,
            "  subgroups:           {}",
            has(wgpu::Features::SUBGROUP)
        )?;
        writeln!(
            f,
            "  timestamp queries:   {}",
            has(wgpu::Features::TIMESTAMP_QUERY)
        )?;
        writeln!(
            f,
            "  max buffer size:     {} MiB",
            mib(self.limits.max_buffer_size)
        )?;
        write!(
            f,
            "  max storage binding: {} MiB",
            mib(self.limits.max_storage_buffer_binding_size)
        )
    }
}

/// A GPU device plus queue used by the renderer.
#[derive(Debug, Clone)]
pub struct GpuContext {
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl GpuContext {
    /// Creates a device without a window on the best adapter ([`select_adapter`]).
    pub async fn new_headless(instance: &wgpu::Instance) -> Result<Self, GpuError> {
        let adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
        let adapter = select_adapter(&adapters, None).ok_or(GpuError::NoAdapter)?;
        let (device, queue) = adapter.request_device(&device_descriptor(&adapter)).await?;
        log::info!("created headless GPU device on {}", adapter.get_info().name);
        Ok(Self {
            adapter,
            device,
            queue,
        })
    }

    /// Wraps a device that someone else (e.g. the GUI) created.
    pub fn from_parts(adapter: wgpu::Adapter, device: wgpu::Device, queue: wgpu::Queue) -> Self {
        Self {
            adapter,
            device,
            queue,
        }
    }

    pub fn report(&self) -> AdapterReport {
        AdapterReport::of(&self.adapter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::{Backend, DeviceType, Features};

    #[test]
    fn prefers_discrete_vulkan_over_dx12_and_cpu() {
        let vk = adapter_score(DeviceType::DiscreteGpu, Backend::Vulkan, WANTED_FEATURES);
        let dx = adapter_score(
            DeviceType::DiscreteGpu,
            Backend::Dx12,
            Features::TIMESTAMP_QUERY,
        );
        let cpu = adapter_score(DeviceType::Cpu, Backend::Vulkan, WANTED_FEATURES);
        assert!(vk > dx);
        assert!(dx > cpu);
    }

    #[test]
    fn more_features_win_on_same_backend() {
        let full = adapter_score(DeviceType::DiscreteGpu, Backend::Vulkan, WANTED_FEATURES);
        let none = adapter_score(DeviceType::DiscreteGpu, Backend::Vulkan, Features::empty());
        assert!(full > none);
    }
}
