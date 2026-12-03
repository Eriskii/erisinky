//! Thin OS shims for the few platform-specific calls the engine makes (page cache control, memory footprint).

use std::os::fd::RawFd;

/// The OS page size (16 KiB on Apple Silicon, usually 4 KiB on Linux).
pub fn page_size() -> usize {
    let p = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if p > 0 { p as usize } else { 4096 }
}

/// Keep this file's data out of the page cache.
///
/// macOS: `F_NOCACHE`, which makes every later read/write on `fd` uncached.
/// Linux has no per-fd equivalent short of `O_DIRECT` (which needs aligned buffers, offsets and lengths), so this
/// only drops what is cached right now; streaming callers should also call [`drop_cached`] after their I/O.
pub fn set_nocache(fd: RawFd) -> std::io::Result<()> {
    #[cfg(target_os = "macos")]
    let rc = unsafe { libc::fcntl(fd, libc::F_NOCACHE, 1) };
    #[cfg(not(target_os = "macos"))]
    let rc = unsafe { libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED) };
    if rc < 0 { Err(std::io::Error::last_os_error()) } else { Ok(()) }
}

/// Drop `[off, off + len)` of `fd` from the page cache (no-op on macOS, where [`set_nocache`] already covers it).
#[allow(unused_variables)]
pub fn drop_cached(fd: RawFd, off: u64, len: u64) {
    #[cfg(not(target_os = "macos"))]
    unsafe {
        libc::posix_fadvise(fd, off as libc::off_t, len as libc::off_t, libc::POSIX_FADV_DONTNEED);
    }
}

/// Turn off read-ahead for `fd` (random access pattern).
pub fn disable_readahead(fd: RawFd) -> std::io::Result<()> {
    #[cfg(target_os = "macos")]
    let rc = unsafe { libc::fcntl(fd, libc::F_RDAHEAD, 0) };
    #[cfg(not(target_os = "macos"))]
    let rc = unsafe { libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_RANDOM) };
    if rc < 0 { Err(std::io::Error::last_os_error()) } else { Ok(()) }
}

/// Process memory/IO accounting.
#[derive(Clone, Copy, Debug, Default)]
pub struct Rusage {
    /// macOS `ri_phys_footprint`: dirty/anonymous memory + GPU allocations charged to the process, excluding clean
    /// file-backed pages (e.g. the mmapped weights). Linux approximation: anonymous + shmem RSS + DRM-resident
    /// GPU memory (`/proc/self/fdinfo`).
    pub phys_footprint: u64,
    /// Peak of `phys_footprint` (Linux: peak RSS, `VmHWM`, which also counts file-backed pages).
    pub lifetime_max_phys_footprint: u64,
    pub disk_bytes_read: u64,
    pub disk_bytes_written: u64,
}

#[cfg(target_os = "macos")]
pub fn rusage() -> Rusage {
    let mut ri: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, &mut ri as *mut _ as *mut libc::rusage_info_t)
    };
    if rc != 0 { return Rusage::default(); }
    Rusage {
        phys_footprint: ri.ri_phys_footprint,
        lifetime_max_phys_footprint: ri.ri_lifetime_max_phys_footprint,
        disk_bytes_read: ri.ri_diskio_bytesread,
        disk_bytes_written: ri.ri_diskio_byteswritten,
    }
}

#[cfg(not(target_os = "macos"))]
pub fn rusage() -> Rusage {
    fn kib_field(status: &str, key: &str) -> u64 {
        status.lines().find_map(|l| l.strip_prefix(key))
            .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
            .map_or(0, |k| k * 1024)
    }
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let io = std::fs::read_to_string("/proc/self/io").unwrap_or_default();
    let io_field = |key: &str| io.lines().find_map(|l| l.strip_prefix(key)).and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
    Rusage {
        phys_footprint: kib_field(&status, "RssAnon:") + kib_field(&status, "RssShmem:") + drm_resident_bytes(),
        lifetime_max_phys_footprint: kib_field(&status, "VmHWM:"),
        disk_bytes_read: io_field("read_bytes:"),
        disk_bytes_written: io_field("write_bytes:"),
    }
}

/// Sum of `drm-resident-*` over this process's DRM clients (each client counted once).
#[cfg(not(target_os = "macos"))]
fn drm_resident_bytes() -> u64 {
    let Ok(dir) = std::fs::read_dir("/proc/self/fdinfo") else { return 0 };
    let mut seen = std::collections::HashSet::new();
    let mut total = 0u64;
    for ent in dir.flatten() {
        let Ok(info) = std::fs::read_to_string(ent.path()) else { continue };
        let Some(client) = info.lines().find_map(|l| l.strip_prefix("drm-client-id:")) else { continue };
        if !seen.insert(client.trim().to_string()) { continue; }
        for l in info.lines() {
            let Some(rest) = l.strip_prefix("drm-resident-") else { continue };
            let Some((_, v)) = rest.split_once(':') else { continue };
            let mut it = v.split_whitespace();
            let (Some(n), unit) = (it.next().and_then(|n| n.parse::<u64>().ok()), it.next()) else { continue };
            total += n * match unit { Some("KiB") => 1 << 10, Some("MiB") => 1 << 20, Some("GiB") => 1 << 30, _ => 1 };
        }
    }
    total
}
