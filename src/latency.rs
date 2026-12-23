//! Numbers for `beebit bench`: how evenly tokens come, and how fast the disk answers random reads.

use crate::moe::read_exact_at;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;
use std::time::Instant;

/// Spread of a list of times, in the unit of the list.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spread {
    pub median: f64,
    /// 95% of the times are not longer than this.
    pub p95: f64,
    pub longest: f64,
}

impl Spread {
    pub fn of(times: &[f64]) -> Option<Self> {
        let mut v = times.to_vec();
        v.sort_by(f64::total_cmp);
        let at = |share: f64| v[((share * v.len() as f64).ceil() as usize).clamp(1, v.len()) - 1];
        (!v.is_empty()).then(|| Self { median: at(0.5), p95: at(0.95), longest: at(1.0) })
    }
}

/// Reads must start and end on a multiple of this when the file cache is bypassed.
const ALIGN: usize = 4096;

/// Opens `path` so that reads come from the disk, not from the file cache of the system.
fn open_uncached(path: &Path) -> io::Result<File> {
    let mut o = OpenOptions::new();
    o.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        o.custom_flags(FILE_FLAG_NO_BUFFERING);
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        const O_DIRECT: i32 = if cfg!(target_arch = "aarch64") { 0x1_0000 } else { 0x4000 };
        o.custom_flags(O_DIRECT);
    }
    let f = o.open(path)?;
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        extern "C" {
            fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        }
        const F_NOCACHE: i32 = 48;
        if unsafe { fcntl(f.as_raw_fd(), F_NOCACHE, 1) } == -1 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(f)
}

/// Milliseconds of `n` reads of `block` bytes (a multiple of 4096) at random places of `path`, one at a
/// time and past the file cache.
pub fn random_reads(path: &Path, block: usize, n: usize) -> io::Result<Vec<f64>> {
    assert!(block > 0 && block % ALIGN == 0);
    let f = open_uncached(path)?;
    let places = (f.metadata()?.len() as usize / ALIGN).saturating_sub(block / ALIGN) as u64;
    if places == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "the file is too small"));
    }
    let mut buf = vec![0u8; block + ALIGN];
    let skip = buf.as_ptr().align_offset(ALIGN);
    let buf = &mut buf[skip..skip + block];
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut times = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let t = Instant::now();
        read_exact_at(&f, buf, (s >> 20) % places * ALIGN as u64)?;
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    Ok(times)
}

/// Asks the system to forget the cached parts of `path`; false where it cannot be asked.
pub fn forget_file(path: &Path) -> bool {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        use std::os::fd::AsRawFd;
        extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        const POSIX_FADV_DONTNEED: i32 = 4;
        File::open(path).is_ok_and(|f| unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) } == 0)
    }
    #[cfg(windows)]
    {
        // Windows drops the cached parts of a file that is opened without buffering.
        open_uncached(path).is_ok()
    }
    #[cfg(not(any(all(target_os = "linux", target_pointer_width = "64"), windows)))]
    {
        let _ = path;
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread_uses_the_nearest_rank() {
        let v: Vec<f64> = (1..=100).rev().map(f64::from).collect();
        assert_eq!(Spread::of(&v), Some(Spread { median: 50.0, p95: 95.0, longest: 100.0 }));
        assert_eq!(Spread::of(&[7.0]), Some(Spread { median: 7.0, p95: 7.0, longest: 7.0 }));
        // One long pause in 24 tokens shows only as the longest one.
        let mut v = vec![10.0; 23];
        v.push(500.0);
        assert_eq!(Spread::of(&v), Some(Spread { median: 10.0, p95: 10.0, longest: 500.0 }));
        assert_eq!(Spread::of(&[]), None);
    }

    #[test]
    fn random_reads_stay_inside_the_file() {
        let path = std::env::temp_dir().join(format!("beebit_test_reads_{}.bin", std::process::id()));
        std::fs::write(&path, vec![1u8; 3 * ALIGN + 100]).unwrap();
        // A temporary folder kept in RAM may refuse uncached reads.
        if let Ok(t) = random_reads(&path, ALIGN, 50) {
            assert!(t.len() == 50 && t.iter().all(|&t| t >= 0.0));
        }
        assert!(random_reads(&path, 4 * ALIGN, 1).is_err());
        forget_file(&path);
        assert_eq!(std::fs::read(&path).unwrap().len(), 3 * ALIGN + 100);
        std::fs::remove_file(&path).unwrap();
    }
}
