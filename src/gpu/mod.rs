//! GPU backend, selected per target: Metal on macOS, Vulkan everywhere else.
//!
//! Every backend exposes the same surface, so engine code is written once:
//! - `Gpu` (device + queue + kernels by name), `Buf`, `CmdBuf`, `Pso`, `Enc` (a compute encoder whose
//!   `buf`/`bytes`/`dispatch`/`dispatch_indirect`/`barrier` mirror Metal's `[[buffer(i)]]` binding model);
//! - `prelude::*`, the traits that give `Buf` its `contents()`/`length()` and `CmdBuf` its
//!   `commit()`/`waitUntilCompleted()`/`GPUStartTime()`/`GPUEndTime()`.

#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
pub use metal::*;

#[cfg(not(target_os = "macos"))]
mod vulkan;
#[cfg(not(target_os = "macos"))]
pub use vulkan::*;
