//! Small OS differences (macOS vs Linux) that the engine needs outside the GPU backend.

use std::os::fd::RawFd;

/// Ask the OS not to keep this file's data in the page cache (the K/V and expert spill files
/// exist to keep their contents out of memory).
/// macOS: `F_NOCACHE`. Linux has no per-descriptor switch without the alignment rules of
/// `O_DIRECT`, so this is a no-op there and callers drop cached pages with `drop_cache`.
pub fn set_nocache(fd: RawFd) -> bool {
    #[cfg(target_os = "macos")]
    { unsafe { libc::fcntl(fd, libc::F_NOCACHE, 1) != -1 } }
    #[cfg(not(target_os = "macos"))]
    { let _ = fd; true }
}

/// Turn read-ahead off for random access (macOS `F_RDAHEAD`, Linux `POSIX_FADV_RANDOM`).
pub fn set_no_readahead(fd: RawFd) {
    #[cfg(target_os = "macos")]
    unsafe { libc::fcntl(fd, libc::F_RDAHEAD, 0); }
    #[cfg(target_os = "linux")]
    unsafe { libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_RANDOM); }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    { let _ = fd; }
}

/// Drop the cached pages of a byte range of a file (Linux; a no-op elsewhere because `set_nocache` covers it).
pub fn drop_cache(fd: RawFd, off: u64, len: u64) {
    #[cfg(target_os = "linux")]
    unsafe { libc::posix_fadvise(fd, off as libc::off_t, len as libc::off_t, libc::POSIX_FADV_DONTNEED); }
    #[cfg(not(target_os = "linux"))]
    { let _ = (fd, off, len); }
}

/// Physical memory footprint of this process in bytes (0 if unknown).
pub fn phys_footprint() -> u64 {
    #[cfg(target_os = "macos")]
    unsafe {
        let mut ri: libc::rusage_info_v4 = std::mem::zeroed();
        if libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, &mut ri as *mut _ as *mut libc::rusage_info_t) == 0 { ri.ri_phys_footprint } else { 0 }
    }
    #[cfg(target_os = "linux")]
    {
        let s = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
        let rss: u64 = s.split_whitespace().nth(1).and_then(|v| v.parse().ok()).unwrap_or(0);
        rss * unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    { 0 }
}
