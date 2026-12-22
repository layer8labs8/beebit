//! Phone access: what `server.rs` needs to let a phone on the same Wi-Fi use the web page.
//! The computer's address on the network, the access code, and the QR code that carries both.

use std::hash::{BuildHasher, Hasher};
use std::net::{IpAddr, Ipv4Addr, ToSocketAddrs, UdpSocket};
use std::path::PathBuf;

/// The computer's private IPv4 address on its network, or `None` without one. Public addresses are
/// never returned, so phone access cannot open the computer to the internet by itself.
pub fn lan_ip() -> Option<Ipv4Addr> {
    // "Connecting" a UDP socket sends nothing; it only makes the system choose the outgoing address.
    let by_route = UdpSocket::bind("0.0.0.0:0")
        .and_then(|s| s.connect("192.0.2.1:9").and_then(|_| s.local_addr()))
        .ok()
        .map(|a| a.ip());
    let by_name = std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .ok()
        .and_then(|name| (name.as_str(), 0u16).to_socket_addrs().ok())
        .into_iter()
        .flatten()
        .map(|a| a.ip());
    by_route.into_iter().chain(by_name).find_map(|ip| match ip {
        IpAddr::V4(v4) if v4.is_private() => Some(v4),
        _ => None,
    })
}

/// 32 characters that are hard to mix up when typed by hand (no `l`, `o`, `0`, `1`).
const CODE_CHARS: &[u8; 32] = b"abcdefghijkmnpqrstuvwxyz23456789";
const CODE_LEN: usize = 12;

/// A random access code of 60 bits. The randomness is the operating system's: std seeds
/// `RandomState` with it, and a new thread draws a new seed.
pub fn new_code() -> String {
    let seed = std::thread::spawn(|| std::hash::RandomState::new().build_hasher().finish()).join().unwrap_or_else(|_| {
        std::hash::RandomState::new().build_hasher().finish()
    });
    (0..CODE_LEN).map(|i| CODE_CHARS[(seed >> (5 * i)) as usize & 31] as char).collect()
}

fn code_file() -> PathBuf {
    crate::pull::beebit_home().join("phone_code")
}

fn is_code(s: &str) -> bool {
    s.len() == CODE_LEN && s.bytes().all(|b| CODE_CHARS.contains(&b))
}

/// The code kept from the last time, so a phone that was connected once stays connected.
pub fn saved_code() -> String {
    match std::fs::read_to_string(code_file()) {
        Ok(s) if is_code(s.trim()) => s.trim().to_string(),
        _ => save_code(new_code()),
    }
}

/// Stores `code` for the next start. When it cannot be stored, it still works until BeeBit closes.
pub fn save_code(code: String) -> String {
    let path = code_file();
    let _ = std::fs::create_dir_all(crate::pull::beebit_home());
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    if let Ok(mut f) = opts.open(path) {
        let _ = std::io::Write::write_all(&mut f, code.as_bytes());
    }
    code
}

/// Side of the QR code in modules (version 3).
pub const QR_SIZE: usize = 29;
/// Longest text the code holds (version 3, error correction L, byte mode).
pub const QR_MAX_BYTES: usize = 53;
const QR_DATA: usize = 55;
const QR_ECC: usize = 15;

pub type QrCode = [[bool; QR_SIZE]; QR_SIZE];

/// QR code of `text` (`true` = dark), or `None` if it is longer than [`QR_MAX_BYTES`].
/// Only one size of code is implemented; an address with an access code always fits.
pub fn qr_code(text: &str) -> Option<QrCode> {
    if text.len() > QR_MAX_BYTES {
        return None;
    }
    // Byte mode (0100), 8-bit length, the text, a 0000 end: everything is shifted by 4 bits.
    let mut words = vec![0x40 | (text.len() >> 4) as u8];
    let mut low = (text.len() & 15) as u8;
    for b in text.bytes() {
        words.push(low << 4 | b >> 4);
        low = b & 15;
    }
    words.push(low << 4);
    for pad in [0xEC, 0x11].iter().cycle().take(QR_DATA - words.len()) {
        words.push(*pad);
    }
    words.extend(reed_solomon(&words));

    let (mut dark, mut fixed) = ([[false; QR_SIZE]; QR_SIZE], [[false; QR_SIZE]; QR_SIZE]);
    let mut set = |x: usize, y: usize, on: bool| {
        dark[y][x] = on;
        fixed[y][x] = true;
    };
    for i in 0..QR_SIZE {
        set(6, i, i % 2 == 0);
        set(i, 6, i % 2 == 0);
    }
    // Corner squares with their light border, then the small one.
    for (cx, cy) in [(3i32, 3i32), (QR_SIZE as i32 - 4, 3), (3, QR_SIZE as i32 - 4)] {
        for dy in -4..=4i32 {
            for dx in -4..=4i32 {
                let (x, y) = (cx + dx, cy + dy);
                if (0..QR_SIZE as i32).contains(&x) && (0..QR_SIZE as i32).contains(&y) {
                    let ring = dx.abs().max(dy.abs());
                    set(x as usize, y as usize, ring != 2 && ring != 4);
                }
            }
        }
    }
    for dy in 0..5usize {
        for dx in 0..5usize {
            set(20 + dx, 20 + dy, dx.abs_diff(2).max(dy.abs_diff(2)) != 1);
        }
    }
    // Reserve the format cells; `with_mask` fills them.
    for (x, y, _) in format_cells(0) {
        set(x, y, false);
    }

    // Data bits run in two-module columns from the right, up and down in turn.
    let mut bit = 0usize;
    let mut right = QR_SIZE - 1;
    loop {
        for step in 0..QR_SIZE {
            let y = if (right + 1) & 2 == 0 { QR_SIZE - 1 - step } else { step };
            for x in [right, right - 1] {
                if !fixed[y][x] {
                    dark[y][x] = words.get(bit / 8).is_some_and(|w| w >> (7 - bit % 8) & 1 == 1);
                    bit += 1;
                }
            }
        }
        match right {
            8 => right = 5,
            0..=2 => break,
            _ => right -= 2,
        }
    }
    (0..8u32).map(|mask| with_mask(&dark, &fixed, mask)).min_by_key(roughness)
}

/// Remainder of the data words, over GF(256) with the QR polynomial 0x11D.
fn reed_solomon(data: &[u8]) -> [u8; QR_ECC] {
    fn mul(a: u8, b: u8) -> u8 {
        (0..8).rev().fold(0u8, |z, i| (z << 1) ^ ((z >> 7) * 0x1D) ^ ((b >> i & 1) * a))
    }
    let mut divisor = [0u8; QR_ECC];
    divisor[QR_ECC - 1] = 1;
    let mut root = 1u8;
    for _ in 0..QR_ECC {
        for j in 0..QR_ECC {
            divisor[j] = mul(divisor[j], root) ^ divisor.get(j + 1).copied().unwrap_or(0);
        }
        root = mul(root, 2);
    }
    let mut rem = [0u8; QR_ECC];
    for &b in data {
        let factor = b ^ rem[0];
        rem.rotate_left(1);
        rem[QR_ECC - 1] = 0;
        for (r, &d) in rem.iter_mut().zip(&divisor) {
            *r ^= mul(d, factor);
        }
    }
    rem
}

/// Both copies of the 15 format bits (level L and the mask number), and the always-dark module.
fn format_cells(mask: u32) -> impl Iterator<Item = (usize, usize, bool)> {
    let data = 1 << 3 | mask;
    let rem = (0..10).fold(data, |r, _| (r << 1) ^ ((r >> 9) * 0x537));
    let bits = (data << 10 | rem) ^ 0x5412;
    let n = QR_SIZE;
    (0..15usize)
        .flat_map(move |i| {
            let on = bits >> i & 1 == 1;
            let first = match i {
                0..=5 => (8, i),
                6 => (8, 7),
                7 => (8, 8),
                8 => (7, 8),
                _ => (14 - i, 8),
            };
            let second = if i < 8 { (n - 1 - i, 8) } else { (8, n - 15 + i) };
            [(first.0, first.1, on), (second.0, second.1, on)]
        })
        .chain([(8, n - 8, true)])
}

fn with_mask(dark: &QrCode, fixed: &QrCode, mask: u32) -> QrCode {
    let mut out = *dark;
    for y in 0..QR_SIZE {
        for x in 0..QR_SIZE {
            let flip = match mask {
                0 => (x + y) % 2 == 0,
                1 => y % 2 == 0,
                2 => x % 3 == 0,
                3 => (x + y) % 3 == 0,
                4 => (x / 3 + y / 2) % 2 == 0,
                5 => x * y % 2 + x * y % 3 == 0,
                6 => (x * y % 2 + x * y % 3) % 2 == 0,
                _ => ((x + y) % 2 + x * y % 3) % 2 == 0,
            };
            out[y][x] ^= flip && !fixed[y][x];
        }
    }
    for (x, y, on) in format_cells(mask) {
        out[y][x] = on;
    }
    out
}

/// Long runs and 2x2 blocks of one colour make a code harder to read; fewer is better.
fn roughness(q: &QrCode) -> usize {
    let mut bad = 0;
    for a in 0..QR_SIZE {
        for along_x in [true, false] {
            let at = |b: usize| if along_x { q[a][b] } else { q[b][a] };
            let mut run = 1;
            for b in 1..QR_SIZE {
                run = if at(b) == at(b - 1) { run + 1 } else { 1 };
                bad += match run {
                    0..=4 => 0,
                    5 => 3,
                    _ => 1,
                };
            }
        }
    }
    for y in 1..QR_SIZE {
        for x in 1..QR_SIZE {
            let c = q[y][x];
            bad += 3 * usize::from(c == q[y - 1][x] && c == q[y][x - 1] && c == q[y - 1][x - 1]);
        }
    }
    bad
}

/// The code as text for a terminal, two rows per line, light on dark with a light border.
pub fn qr_text(q: &QrCode) -> String {
    let light = |x: i32, y: i32| {
        let inside = (0..QR_SIZE as i32).contains(&x) && (0..QR_SIZE as i32).contains(&y);
        !inside || !q[y as usize][x as usize]
    };
    let n = QR_SIZE as i32;
    let mut out = String::new();
    for y in (-2..n + 2).step_by(2) {
        out.push_str("  ");
        for x in -2..n + 2 {
            out.push(match (light(x, y), y + 1 < n + 2 && light(x, y + 1)) {
                (true, true) => '█',
                (true, false) => '▀',
                (false, true) => '▄',
                (false, false) => ' ',
            });
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reed-Solomon: a codeword has no remainder. The hash pins a code that an outside reader
    /// (OpenCV) read back correctly.
    #[test]
    fn qr_code_is_well_formed() {
        let data: Vec<u8> = (0..QR_DATA as u8).map(|i| i.wrapping_mul(37) ^ 0x5A).collect();
        let ecc = reed_solomon(&data);
        let mut whole = data;
        whole.extend(ecc);
        assert_eq!(reed_solomon(&whole), [0u8; QR_ECC]);
        assert!(qr_code(&"x".repeat(QR_MAX_BYTES)).is_some());
        assert!(qr_code(&"x".repeat(QR_MAX_BYTES + 1)).is_none());
        let q = qr_code("http://192.168.1.20:11434/#key=abcdefghijkm").unwrap();
        let hash = q.iter().flatten().fold(0xcbf29ce484222325u64, |h, &d| (h ^ d as u64).wrapping_mul(0x100000001b3));
        assert_eq!(hash, 0x248d41b6954fd580);
    }

    #[test]
    fn longest_link_fits_and_codes_differ() {
        let (a, b) = (new_code(), new_code());
        assert!(is_code(&a) && is_code(&b));
        assert_ne!(a, b);
        assert!(qr_code(&format!("http://192.168.255.255:65535/#key={a}")).is_some());
        assert!(!is_code("abc") && !is_code("abcdefghijk1"));
    }
}
