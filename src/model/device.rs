//! Explicit device selection for training and inference.

use candle_core::Device;

pub fn select_device() -> Result<Device, String> {
    let requested = std::env::var("NUMI_DEVICE").unwrap_or_else(|_| "auto".to_owned());
    match requested.to_ascii_lowercase().as_str() {
        "cpu" => Ok(Device::Cpu),
        "cuda" => cuda_device(),
        "auto" => {
            #[cfg(feature = "cuda")]
            {
                if let Ok(device) = Device::new_cuda(0) {
                    return Ok(device);
                }
            }
            Ok(Device::Cpu)
        }
        other => Err(format!(
            "unsupported NUMI_DEVICE={other}; use cpu, cuda, or auto"
        )),
    }
}

#[cfg(feature = "cuda")]
fn cuda_device() -> Result<Device, String> {
    Device::new_cuda(0).map_err(|error| format!("CUDA device 0 is unavailable: {error}"))
}

#[cfg(not(feature = "cuda"))]
fn cuda_device() -> Result<Device, String> {
    Err("CUDA support was not compiled. Build with --features \"candle-engine cuda\"".to_owned())
}
