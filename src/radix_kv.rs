//! Persistent disk + RAM Radix Prefix Tree KV-Cache (`RadixKvCache` -> single-file `.beekv` arena).
//!
//! Avoids re-evaluating shared prompt prefixes (system prompts, RAG contexts, multi-turn history)
//! across requests and process restarts.
//!
//! `RadixKvCache` partitions prompts into chained 128-bit content hashes per 16-token block:
//!   `H_k = Mix128(H_{k-1}, model_fingerprint, tokens[16k .. 16(k+1)])`
//! and persists F16 `K` and `V` tensors in:
//! 1. An in-memory `Arc`-shared LRU cache (no buffer cloning on hits), and
//! 2. One append-only `arena_<model_sig>.beekv` file per model with an in-memory
//!    `HashMap<u128, u64>` offset index.

use crate::engine::{KvCache, ModelConfig};
use std::collections::{HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const KV_BLOCK_TOKENS: usize = 16;
const ARENA_MAGIC: &[u8; 8] = b"BEEKVA02";
const ARENA_HEADER_BYTES: u64 = 24; // 8B magic + 16B model_sig
const RECORD_HEADER_BYTES: u64 = 32; // 16B hash + 4B num_layers + 4B kv_dim + 8B payload_bytes

struct CachedBlock {
    /// Contiguous `[K_f16 | V_f16]` slice of length `2 * num_layers * KV_BLOCK_TOKENS * kv_dim`.
    kv_f16: Vec<u16>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RadixCacheStats {
    pub matched_tokens: usize,
    pub ram_hits: usize,
    pub disk_hits: usize,
    pub stored_blocks: usize,
}

pub struct RadixKvCache {
    arena_file: Option<File>,
    arena_end: u64,
    disk_index: HashMap<u128, u64>,
    model_sig: u128,
    num_layers: usize,
    kv_dim: usize,
    /// K (or V) values per block: every layer with its own cache, `KV_BLOCK_TOKENS` positions.
    elems_per_block: usize,
    max_ram_blocks: usize,
    ram_blocks: HashMap<u128, Arc<CachedBlock>>,
    lru: VecDeque<u128>,
    /// Models with a recurrent state (Qwen3.5) cannot resume from cached K/V blocks.
    disabled: bool,
}

impl RadixKvCache {
    /// Creates a new persistent Radix KV-Cache backed by a single append-only `.beekv` arena file.
    /// `cache_dir`: optional directory on disk (e.g. `models/.beekv`) for cross-restart persistence.
    pub fn new(
        model_path: &Path,
        cfg: &ModelConfig,
        cache_dir: Option<PathBuf>,
        max_ram_mb: usize,
    ) -> Self {
        let model_sig = compute_model_fingerprint(model_path, cfg);
        let elems_per_block = KV_BLOCK_TOKENS * cfg.kv_values_per_token();
        let payload_bytes = (elems_per_block * 2 * 2) as u64; // K + V in u16 (F16)
        let max_ram_blocks =
            ((max_ram_mb.max(8) * 1024 * 1024) / (payload_bytes as usize).max(1)).max(4);

        let mut arena_file = None;
        let mut arena_end = ARENA_HEADER_BYTES;
        let mut disk_index = HashMap::new();
        let disabled = cfg.gdn.is_some();

        if let Some(ref dir) = cache_dir.filter(|_| !disabled) {
            if fs::create_dir_all(dir).is_ok() {
                let arena_path = dir.join(format!("arena_{model_sig:032x}.beekv"));
                if let Ok((f, end, idx)) = open_and_index_arena(
                    &arena_path,
                    model_sig,
                    cfg.num_layers,
                    cfg.kv_dim,
                    payload_bytes,
                ) {
                    arena_file = Some(f);
                    arena_end = end;
                    disk_index = idx;
                }
            }
        }

        Self {
            arena_file,
            arena_end,
            disk_index,
            model_sig,
            num_layers: cfg.num_layers,
            kv_dim: cfg.kv_dim,
            elems_per_block,
            max_ram_blocks,
            ram_blocks: HashMap::new(),
            lru: VecDeque::new(),
            disabled,
        }
    }

    /// Lets go of the arena file; the RAM blocks stay. The lock is dropped by name: closing the file
    /// is not enough while a program started meanwhile still holds a copy of the handle.
    pub fn close_disk(&mut self) {
        if let Some(f) = self.arena_file.take() {
            let _ = f.unlock();
        }
        self.disk_index.clear();
    }

    /// Number of blocks currently indexed in the persistent SSD arena file.
    pub fn disk_block_count(&self) -> usize {
        self.disk_index.len()
    }

    /// Computes chained 128-bit Radix hashes for every complete 16-token prefix block in `tokens`.
    /// Leaves at least 1 final token uncached (`max_usable = tokens.len().saturating_sub(1)`)
    /// so the model always executes the final prompt token to produce fresh output logits.
    pub fn block_hashes(&self, tokens: &[u32]) -> Vec<u128> {
        let max_usable = tokens.len().saturating_sub(1);
        let n_blocks = max_usable / KV_BLOCK_TOKENS;
        let mut hashes = Vec::with_capacity(n_blocks);
        let mut h = self.model_sig;
        for b in 0..n_blocks {
            let slice = &tokens[b * KV_BLOCK_TOKENS..(b + 1) * KV_BLOCK_TOKENS];
            h = chain_hash_block(h, slice);
            hashes.push(h);
        }
        hashes
    }

    /// Restores the longest matching cached prefix from RAM / SSD arena directly into `kv` starting at pos 0.
    /// Returns `RadixCacheStats` with `matched_tokens` (exact starting position for incremental prefill).
    pub fn restore_prefix(&mut self, tokens: &[u32], kv: &mut KvCache) -> RadixCacheStats {
        if self.disabled {
            return RadixCacheStats::default();
        }
        let hashes = self.block_hashes(tokens);
        let mut stats = RadixCacheStats::default();
        let total_elems = self.elems_per_block;
        let expected_bytes = total_elems * 4; // K + V u16 bytes
        let mut file_cursor: Option<u64> = None;

        for (b_idx, &h) in hashes.iter().enumerate() {
            let pos_start = b_idx * KV_BLOCK_TOKENS;
            if pos_start + KV_BLOCK_TOKENS > kv.max_seq_len {
                break;
            }

            let blk_arc: Option<Arc<CachedBlock>> = if let Some(blk) = self.ram_blocks.get(&h) {
                stats.ram_hits += 1;
                Some(Arc::clone(blk))
            } else if let Some(&payload_off) = self.disk_index.get(&h) {
                let loaded = self.read_arena_block(payload_off, total_elems, expected_bytes, &mut file_cursor);
                if let Some(blk) = loaded {
                    stats.disk_hits += 1;
                    let arc = Arc::new(blk);
                    self.insert_ram_lru(h, Arc::clone(&arc));
                    Some(arc)
                } else {
                    None
                }
            } else {
                None
            };

            let Some(blk) = blk_arc else {
                // Radix prefix diverges here; stop restoring.
                break;
            };

            let k_src = &blk.kv_f16[..total_elems];
            let v_src = &blk.kv_f16[total_elems..];
            let mut src_off = 0usize;
            for (l, kvd) in kv.own_layers().collect::<Vec<_>>() {
                let n = KV_BLOCK_TOKENS * kvd;
                kv.write_rows_f16(l, pos_start, &k_src[src_off..src_off + n], &v_src[src_off..src_off + n]);
                src_off += n;
            }
            stats.matched_tokens = pos_start + KV_BLOCK_TOKENS;
        }
        stats
    }

    /// Persists all newly computed complete 16-token blocks in `tokens` (from `already_cached` onward)
    /// into both RAM LRU and the single append-only SSD `.beekv` arena file in one sequential burst.
    pub fn store_prefix(&mut self, tokens: &[u32], already_cached: usize, kv: &KvCache) -> usize {
        if self.disabled {
            return 0;
        }
        let hashes = self.block_hashes(tokens);
        let start_blk = already_cached / KV_BLOCK_TOKENS;
        let total_elems = self.elems_per_block;
        let payload_bytes = (total_elems * 4) as u64;
        let mut stored = 0usize;
        let mut sought_to_end = false;

        for (b_idx, &h) in hashes.iter().enumerate().skip(start_blk) {
            let pos_start = b_idx * KV_BLOCK_TOKENS;
            if pos_start + KV_BLOCK_TOKENS > kv.max_seq_len {
                break;
            }
            let in_ram = self.ram_blocks.contains_key(&h);
            let on_disk = self.disk_index.contains_key(&h);
            if in_ram && (on_disk || self.arena_file.is_none()) {
                continue;
            }

            let mut kv_f16 = vec![0u16; total_elems * 2];
            {
                let (k_dst, v_dst) = kv_f16.split_at_mut(total_elems);
                let mut dst_off = 0usize;
                for (l, kvd) in kv.own_layers() {
                    let n = KV_BLOCK_TOKENS * kvd;
                    kv.read_rows_f16(l, pos_start, &mut k_dst[dst_off..dst_off + n], &mut v_dst[dst_off..dst_off + n]);
                    dst_off += n;
                }
            }

            if !on_disk {
                if let Some(ref mut f) = self.arena_file {
                    if !sought_to_end {
                        if f.seek(SeekFrom::Start(self.arena_end)).is_ok() {
                            sought_to_end = true;
                        }
                    }
                    if sought_to_end {
                        let mut hdr = [0u8; RECORD_HEADER_BYTES as usize];
                        hdr[0..16].copy_from_slice(&h.to_le_bytes());
                        hdr[16..20].copy_from_slice(&(self.num_layers as u32).to_le_bytes());
                        hdr[20..24].copy_from_slice(&(self.kv_dim as u32).to_le_bytes());
                        hdr[24..32].copy_from_slice(&payload_bytes.to_le_bytes());
                        let raw_bytes = unsafe {
                            std::slice::from_raw_parts(
                                kv_f16.as_ptr() as *const u8,
                                kv_f16.len() * 2,
                            )
                        };
                        if f.write_all(&hdr).is_ok() && f.write_all(raw_bytes).is_ok() {
                            let payload_off = self.arena_end + RECORD_HEADER_BYTES;
                            self.disk_index.insert(h, payload_off);
                            self.arena_end = payload_off + payload_bytes;
                        } else {
                            // Truncate back to last clean boundary on write error
                            let _ = f.set_len(self.arena_end);
                            sought_to_end = false;
                        }
                    }
                }
            }

            if !in_ram {
                self.insert_ram_lru(h, Arc::new(CachedBlock { kv_f16 }));
                stored += 1;
            }
        }

        if sought_to_end {
            if let Some(ref mut f) = self.arena_file {
                let _ = f.flush();
            }
        }
        stored
    }

    fn read_arena_block(
        &mut self,
        payload_off: u64,
        total_elems: usize,
        expected_bytes: usize,
        file_cursor: &mut Option<u64>,
    ) -> Option<CachedBlock> {
        let f = self.arena_file.as_mut()?;
        if *file_cursor != Some(payload_off) {
            f.seek(SeekFrom::Start(payload_off)).ok()?;
        }
        let mut kv_f16 = vec![0u16; total_elems * 2];
        let raw_bytes = unsafe {
            std::slice::from_raw_parts_mut(kv_f16.as_mut_ptr() as *mut u8, expected_bytes)
        };
        if f.read_exact(raw_bytes).is_err() {
            *file_cursor = None;
            return None;
        }
        *file_cursor = Some(payload_off + expected_bytes as u64);
        Some(CachedBlock { kv_f16 })
    }

    fn insert_ram_lru(&mut self, h: u128, blk: Arc<CachedBlock>) {
        if self.ram_blocks.contains_key(&h) {
            return;
        }
        while self.ram_blocks.len() >= self.max_ram_blocks {
            if let Some(old_h) = self.lru.pop_front() {
                self.ram_blocks.remove(&old_h);
            } else {
                break;
            }
        }
        self.ram_blocks.insert(h, blk);
        self.lru.push_back(h);
    }
}

impl Drop for RadixKvCache {
    fn drop(&mut self) {
        self.close_disk();
    }
}

fn open_and_index_arena(
    path: &Path,
    model_sig: u128,
    num_layers: usize,
    kv_dim: usize,
    expected_payload_bytes: u64,
) -> io::Result<(File, u64, HashMap<u128, u64>)> {
    let mut f = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .open(path)?;

    // One process per arena: a second server (or a test run) on the same models folder would
    // append at its own idea of the file end and overwrite the first one's blocks. The lock lives
    // as long as `f`; a process that cannot take it keeps its cache in RAM only.
    f.try_lock().map_err(|e| io::Error::new(io::ErrorKind::WouldBlock, e.to_string()))?;

    let file_len = f.metadata()?.len();
    let mut index = HashMap::new();

    if file_len < ARENA_HEADER_BYTES {
        f.set_len(0)?;
        f.seek(SeekFrom::Start(0))?;
        let mut hdr = [0u8; ARENA_HEADER_BYTES as usize];
        hdr[0..8].copy_from_slice(ARENA_MAGIC);
        hdr[8..24].copy_from_slice(&model_sig.to_le_bytes());
        f.write_all(&hdr)?;
        f.flush()?;
        return Ok((f, ARENA_HEADER_BYTES, index));
    }

    let mut fh = [0u8; ARENA_HEADER_BYTES as usize];
    f.seek(SeekFrom::Start(0))?;
    f.read_exact(&mut fh)?;
    let sig_on_disk = u128::from_le_bytes(fh[8..24].try_into().unwrap());
    if &fh[0..8] != ARENA_MAGIC || sig_on_disk != model_sig {
        f.set_len(0)?;
        f.seek(SeekFrom::Start(0))?;
        let mut hdr = [0u8; ARENA_HEADER_BYTES as usize];
        hdr[0..8].copy_from_slice(ARENA_MAGIC);
        hdr[8..24].copy_from_slice(&model_sig.to_le_bytes());
        f.write_all(&hdr)?;
        f.flush()?;
        return Ok((f, ARENA_HEADER_BYTES, index));
    }

    let mut pos = ARENA_HEADER_BYTES;
    let mut rh = [0u8; RECORD_HEADER_BYTES as usize];
    while pos + RECORD_HEADER_BYTES <= file_len {
        if f.read_exact(&mut rh).is_err() {
            break;
        }
        let h = u128::from_le_bytes(rh[0..16].try_into().unwrap());
        let nl = u32::from_le_bytes([rh[16], rh[17], rh[18], rh[19]]) as usize;
        let kd = u32::from_le_bytes([rh[20], rh[21], rh[22], rh[23]]) as usize;
        let payload_len = u64::from_le_bytes(rh[24..32].try_into().unwrap());
        let payload_off = pos + RECORD_HEADER_BYTES;
        let next_pos = match payload_off.checked_add(payload_len) {
            Some(np) if np <= file_len => np,
            _ => break,
        };
        if nl == num_layers && kd == kv_dim && payload_len == expected_payload_bytes {
            index.insert(h, payload_off);
        }
        pos = next_pos;
        if f.seek(SeekFrom::Start(pos)).is_err() {
            break;
        }
    }

    if pos < file_len {
        // Self-heal any truncated trailing record from an interrupted write
        let _ = f.set_len(pos);
    }

    Ok((f, pos, index))
}

fn compute_model_fingerprint(path: &Path, cfg: &ModelConfig) -> u128 {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x100000001b3u64.wrapping_mul(0x9e3779b97f4a7c15);
    let file_len = path.metadata().map(|m| m.len()).unwrap_or(0);
    let fname = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    // The BeeBit version is part of the key: a release that computes K/V differently must not
    // read blocks an older one stored.
    for &b in fname.as_bytes().iter().chain(env!("CARGO_PKG_VERSION").as_bytes()) {
        h1 = (h1 ^ b as u64).wrapping_mul(0x100000001b3);
        h2 = (h2.rotate_left(7) ^ b as u64).wrapping_mul(0x9e3779b185ebca87);
    }
    for v in [
        file_len,
        cfg.num_layers as u64,
        cfg.hidden_size as u64,
        cfg.kv_dim as u64,
        cfg.vocab_size as u64,
        cfg.rope_theta.to_bits() as u64,
    ] {
        h1 = (h1 ^ v).wrapping_mul(0x100000001b3);
        h2 = (h2.rotate_left(13) ^ v).wrapping_mul(0x9e3779b185ebca87);
    }
    ((h1 as u128) << 64) | (h2 as u128)
}

#[inline]
fn chain_hash_block(prev: u128, block: &[u32]) -> u128 {
    let mut h1 = (prev >> 64) as u64;
    let mut h2 = prev as u64;
    for &tok in block {
        let t = tok as u64;
        h1 = (h1 ^ t).wrapping_mul(0x100000001b3);
        h2 = (h2.rotate_left(11) ^ t.wrapping_mul(0x9e3779b97f4a7c15)).wrapping_mul(0xbf58476d1ce4e5b9);
    }
    h1 ^= h2 >> 29;
    h2 ^= h1 >> 31;
    ((h1 as u128) << 64) | (h2 as u128)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A program started while the arena is open holds a copy of the file handle for a moment. The
    /// arena must be free for the next cache all the same.
    #[test]
    fn arena_is_free_after_drop_though_a_copy_of_the_handle_lives() {
        let dir = std::env::temp_dir().join(format!("beebit_arena_lock_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("arena.beekv");
        let open = || open_and_index_arena(&path, 7, 1, 4, 64);
        let (file, arena_end, disk_index) = open().unwrap();
        let copy = file.try_clone().unwrap();
        let cache = RadixKvCache {
            arena_file: Some(file),
            arena_end,
            disk_index,
            model_sig: 7,
            num_layers: 1,
            kv_dim: 4,
            elems_per_block: 16,
            max_ram_blocks: 4,
            ram_blocks: HashMap::new(),
            lru: VecDeque::new(),
            disabled: false,
        };
        assert!(open().is_err(), "the arena must be locked while a cache uses it");
        drop(cache);
        let again = open();
        drop(copy);
        assert!(again.is_ok(), "arena still locked: {:?}", again.err());
        drop(again);
        let _ = fs::remove_dir_all(&dir);
    }
}
