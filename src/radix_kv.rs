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
/// The arena of one model never grows past this; then new blocks replace the oldest ones.
const MAX_ARENA_BYTES: u64 = 4 << 30;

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

/// How many chats [`SaidTexts`] remembers.
const MAX_SAID: usize = 8;

/// The tokens the last chats really ran with. A model often splits its own words into other tokens
/// than the tokenizer would (most often outside English), so a reply turned back into tokens would
/// not match the cache, and the model would read it again.
#[derive(Default)]
pub struct SaidTexts {
    said: VecDeque<(String, Vec<u32>)>,
    /// The prompt being answered.
    prompt: (String, Vec<u32>),
    /// Length of the prompt in the newest entry of `said`, until the next prompt.
    answered: Option<usize>,
}

impl SaidTexts {
    /// Tokens of `text`: those of the longest remembered chat it goes on from, then `encode` of the
    /// rest. The rest must begin with a control token (`is_control`), so no word spans the joint.
    pub fn encode(&self, text: &str, is_control: impl Fn(&str) -> bool, encode: impl Fn(&str) -> Vec<u32>) -> Vec<u32> {
        let known = self.said.iter().filter(|(t, _)| text.starts_with(t.as_str()) && is_control(&text[t.len()..]));
        match known.max_by_key(|(t, _)| t.len()) {
            Some((t, ids)) => [ids.as_slice(), &encode(&text[t.len()..])].concat(),
            None => encode(text),
        }
    }

    pub fn start(&mut self, prompt: &str, ids: &[u32]) {
        self.prompt = (prompt.to_string(), ids.to_vec());
        self.answered = None;
    }

    /// `ids` are the prompt given to `start` and the reply `text`.
    pub fn finish(&mut self, text: &str, ids: &[u32]) {
        let (mut all, prompt_ids) = std::mem::take(&mut self.prompt);
        if prompt_ids.is_empty() || !ids.starts_with(&prompt_ids) {
            return;
        }
        self.answered = Some(all.len());
        all.push_str(text);
        self.keep(all, ids.to_vec());
    }

    /// The chat will repeat the last reply as `text`: a tool call in the form of the prompt, JSON without what was around it.
    pub fn also(&mut self, text: &str) {
        let (Some(at), Some((all, ids))) = (self.answered, self.said.back()) else { return };
        if &all[at..] != text {
            let (other, ids) = ([&all[..at], text].concat(), ids.clone());
            self.keep(other, ids);
        }
    }

    fn keep(&mut self, text: String, ids: Vec<u32>) {
        self.said.retain(|(t, _)| *t != text);
        if self.said.len() == MAX_SAID {
            self.said.pop_front();
        }
        self.said.push_back((text, ids));
    }
}

pub struct RadixKvCache {
    pub said: SaidTexts,
    arena_file: Option<File>,
    /// Hash of the block in every record of the arena, in file order (0 = empty). All records have the same size.
    slots: Vec<u128>,
    /// The record the next block goes to.
    next_slot: usize,
    max_slots: usize,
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
    /// Creates a new persistent Radix KV-Cache backed by a single `.beekv` arena file of limited size.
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
        let max_slots = (MAX_ARENA_BYTES / (RECORD_HEADER_BYTES + payload_bytes)).max(64) as usize;
        let mut slots = Vec::new();
        let mut disk_index = HashMap::new();
        let disabled = cfg.gdn.is_some();

        if let Some(ref dir) = cache_dir.filter(|_| !disabled) {
            if fs::create_dir_all(dir).is_ok() {
                let arena_path = dir.join(format!("arena_{model_sig:032x}.beekv"));
                if let Ok((f, s, idx)) = open_and_index_arena(
                    &arena_path,
                    model_sig,
                    cfg.num_layers,
                    cfg.kv_dim,
                    payload_bytes,
                    max_slots,
                ) {
                    arena_file = Some(f);
                    slots = s;
                    disk_index = idx;
                }
            }
        }

        Self {
            said: SaidTexts::default(),
            arena_file,
            next_slot: next_slot(&slots, max_slots),
            slots,
            max_slots,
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
        let mut ram_hits = Vec::new();

        for (b_idx, &h) in hashes.iter().enumerate() {
            let pos_start = b_idx * KV_BLOCK_TOKENS;
            if pos_start + KV_BLOCK_TOKENS > kv.max_seq_len {
                break;
            }

            let blk_arc: Option<Arc<CachedBlock>> = if let Some(blk) = self.ram_blocks.get(&h) {
                stats.ram_hits += 1;
                ram_hits.push(h);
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
        // Touch from last block back to first so the shared prefix at the start stays in RAM longest.
        for h in ram_hits.into_iter().rev() {
            self.touch_ram_lru(h);
        }
        stats
    }

    /// Persists all newly computed complete 16-token blocks in `tokens` (from `already_cached` onward)
    /// into both RAM LRU and the SSD `.beekv` arena file.
    pub fn store_prefix(&mut self, tokens: &[u32], already_cached: usize, kv: &KvCache) -> usize {
        if self.disabled {
            return 0;
        }
        let hashes = self.block_hashes(tokens);
        let start_blk = already_cached / KV_BLOCK_TOKENS;
        let total_elems = self.elems_per_block;
        let mut stored = 0usize;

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
                self.write_arena_block(h, &kv_f16);
            }

            if !in_ram {
                self.insert_ram_lru(h, Arc::new(CachedBlock { kv_f16 }));
                stored += 1;
            }
        }

        stored
    }

    /// Bytes from one record of the arena to the next.
    fn slot_bytes(&self) -> u64 {
        RECORD_HEADER_BYTES + (self.elems_per_block * 4) as u64
    }

    /// Writes one block into the next record. Once the arena is full that is the oldest one: it was emptied
    /// before, so a program that ends halfway leaves an empty record, never one with wrong values. The empty
    /// record also shows the next start where to go on.
    fn write_arena_block(&mut self, h: u128, kv_f16: &[u16]) {
        let slot_bytes = self.slot_bytes();
        let Some(f) = self.arena_file.as_mut() else { return };
        let slot = self.next_slot;
        let start = ARENA_HEADER_BYTES + slot as u64 * slot_bytes;
        let mut hdr = [0u8; RECORD_HEADER_BYTES as usize];
        hdr[0..16].copy_from_slice(&h.to_le_bytes());
        hdr[16..20].copy_from_slice(&(self.num_layers as u32).to_le_bytes());
        hdr[20..24].copy_from_slice(&(self.kv_dim as u32).to_le_bytes());
        hdr[24..32].copy_from_slice(&(slot_bytes - RECORD_HEADER_BYTES).to_le_bytes());
        // SAFETY: any `u16` slice is readable as twice as many bytes.
        let raw = unsafe { std::slice::from_raw_parts(kv_f16.as_ptr() as *const u8, kv_f16.len() * 2) };
        let mut put = |at: u64, bytes: &[u8]| f.seek(SeekFrom::Start(at)).and_then(|_| f.write_all(bytes));
        let next = (slot + 1) % self.max_slots;
        let ok = if slot == self.slots.len() {
            put(start, &hdr).and_then(|_| put(start + RECORD_HEADER_BYTES, raw))
        } else {
            put(start + RECORD_HEADER_BYTES, raw).and_then(|_| put(start, &hdr))
        }
        // Empty the record after this one.
        .and_then(|_| if next < self.slots.len() { put(ARENA_HEADER_BYTES + next as u64 * slot_bytes, &[0; 16]) } else { Ok(()) });
        if ok.is_err() {
            if slot == self.slots.len() {
                // The disk is full: back to the last whole record.
                let _ = f.set_len(start);
            } else {
                let _ = put(start, &[0; 16]);
            }
            return;
        }
        if slot == self.slots.len() {
            self.slots.push(h);
        } else {
            self.slots[slot] = h;
        }
        self.disk_index.insert(h, start + RECORD_HEADER_BYTES);
        if let Some(old) = self.slots.get_mut(next).filter(|_| next != slot) {
            self.disk_index.remove(&std::mem::take(old));
        }
        self.next_slot = next;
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

    fn touch_ram_lru(&mut self, h: u128) {
        if self.lru.back() == Some(&h) || !self.ram_blocks.contains_key(&h) {
            return;
        }
        self.lru.retain(|&k| k != h);
        self.lru.push_back(h);
    }

    fn insert_ram_lru(&mut self, h: u128, blk: Arc<CachedBlock>) {
        if self.ram_blocks.contains_key(&h) {
            self.touch_ram_lru(h);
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

/// The record to write next: the empty one, else a new one at the end, else the first.
fn next_slot(slots: &[u128], max_slots: usize) -> usize {
    slots.iter().position(|&h| h == 0).unwrap_or(if slots.len() < max_slots { slots.len() } else { 0 })
}

/// The arena file, the block hash of every record in it, and where each block's values are.
type Arena = (File, Vec<u128>, HashMap<u128, u64>);

fn open_and_index_arena(
    path: &Path,
    model_sig: u128,
    num_layers: usize,
    kv_dim: usize,
    expected_payload_bytes: u64,
    max_slots: usize,
) -> io::Result<Arena> {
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
        return Ok((f, Vec::new(), index));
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
        return Ok((f, Vec::new(), index));
    }

    let mut slots = Vec::new();
    let mut pos = ARENA_HEADER_BYTES;
    let mut rh = [0u8; RECORD_HEADER_BYTES as usize];
    while slots.len() < max_slots && pos + RECORD_HEADER_BYTES <= file_len {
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
        if nl != num_layers || kd != kv_dim || payload_len != expected_payload_bytes {
            break;
        }
        if h != 0 {
            index.insert(h, payload_off);
        }
        slots.push(h);
        pos = next_pos;
        if f.seek(SeekFrom::Start(pos)).is_err() {
            break;
        }
    }

    if pos < file_len {
        // A record cut short by an interrupted write, or a file from before it had a limit
        let _ = f.set_len(pos);
    }

    if slots.len() == max_slots && !slots.contains(&0) {
        // Full without an empty record (a file from before the limit): empty the first, it is written next.
        f.seek(SeekFrom::Start(ARENA_HEADER_BYTES))?;
        f.write_all(&[0; 16])?;
        index.remove(&std::mem::take(&mut slots[0]));
    }

    Ok((f, slots, index))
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
        // What else changes keys and values: the factors of a LongRoPE model, their storage, packed weights.
        (cfg.rope_orig_ctx > 0 && cfg.max_seq_len > cfg.rope_orig_ctx) as u64,
        cfg.kv_q8 as u64,
        cfg.turbo_q4 as u64,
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

    /// The next question of a chat gets the tokens the model wrote, not those of the text.
    #[test]
    fn a_reply_keeps_its_own_tokens() {
        let encode = |t: &str| t.bytes().map(u32::from).collect::<Vec<u32>>();
        let control = |t: &str| t.starts_with('|');
        let mut s = SaidTexts::default();
        let ask = |s: &SaidTexts, t: &str| s.encode(t, control, encode);
        assert_eq!(ask(&s, "|a|"), encode("|a|"));
        s.start("|a|", &encode("|a|"));
        let ran = [encode("|a|"), vec![900, 901]].concat(); // "word" in two tokens of its own
        s.finish("word", &ran);
        assert_eq!(ask(&s, "|a|word|b|"), [ran.clone(), encode("|b|")].concat());
        assert_eq!(ask(&s, "|a|words|b|"), encode("|a|words|b|"), "another reply");
        assert_eq!(ask(&s, "|x|word|b|"), encode("|x|word|b|"), "another chat");
        // The second turn builds on the first; asking the first question again still finds it.
        let p2 = ask(&s, "|a|word|b|");
        s.start("|a|word|b|", &p2);
        let ran2 = [p2, vec![902]].concat();
        s.finish("ok", &ran2);
        assert_eq!(ask(&s, "|a|word|b|ok|c|"), [ran2, encode("|c|")].concat());
        assert_eq!(ask(&s, "|a|word|z|"), [ran, encode("|z|")].concat());
        // The same reply in the form the chat repeats it, until another prompt is asked.
        s.also("OK.");
        assert_eq!(ask(&s, "|a|word|b|OK.|c|"), ask(&s, "|a|word|b|ok|").into_iter().take(9).chain(encode("|c|")).collect::<Vec<_>>());
        s.start("|y|", &encode("|y|"));
        s.also("no");
        assert_eq!(ask(&s, "|y|no|"), encode("|y|no|"));
        // A reply to a prompt that was not announced, or to another one, is not remembered.
        s.finish("ok", &[1, 2]);
        s.start("|q|", &encode("|q|"));
        s.finish("ok", &[1, 2]);
        assert_eq!(ask(&s, "|q|ok|"), encode("|q|ok|"));
        for i in 0..20u32 {
            s.start("|n|", &[7]);
            s.finish(&i.to_string(), &[7, i]);
        }
        assert_eq!(s.said.len(), MAX_SAID);
    }

    /// One layer, 4 values per token; the RAM part holds one block, so reads come from the file.
    fn tiny_cache((file, slots, disk_index): Arena, max_slots: usize) -> RadixKvCache {
        RadixKvCache {
            said: SaidTexts::default(),
            arena_file: Some(file),
            next_slot: next_slot(&slots, max_slots),
            slots,
            max_slots,
            disk_index,
            model_sig: 7,
            num_layers: 1,
            kv_dim: 4,
            elems_per_block: 64,
            max_ram_blocks: 1,
            ram_blocks: HashMap::new(),
            lru: VecDeque::new(),
            disabled: false,
        }
    }

    /// The file stops growing at the limit, keeps the newest blocks with their own values, and goes on
    /// at the right place after a restart, also after one in the middle of a write.
    #[test]
    fn arena_keeps_the_newest_blocks_and_does_not_grow() {
        let dir = std::env::temp_dir().join(format!("beebit_arena_ring_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("arena.beekv");
        const MAX: usize = 5;
        let open = |max| tiny_cache(open_and_index_arena(&path, 7, 1, 4, 256, max).unwrap(), max);
        let block = |h: u128| vec![h as u16 * 3 + 1; 128];
        let holds = |c: &mut RadixKvCache, h: u128| {
            let off = *c.disk_index.get(&h)?;
            Some(c.read_arena_block(off, 64, 256, &mut None).unwrap().kv_f16 == block(h))
        };
        let size = |n: u64| ARENA_HEADER_BYTES + n * (RECORD_HEADER_BYTES + 256);
        let mut c = open(MAX);
        for h in 1..=40u128 {
            c.write_arena_block(h, &block(h));
            // A new start after some of the writes.
            if h % 7 == 0 {
                drop(c);
                c = open(MAX);
            }
            assert!(fs::metadata(&path).unwrap().len() <= size(MAX as u64), "block {h}: the file grew");
            // One record is empty once the file is full.
            let kept = if h < MAX as u128 { h } else { MAX as u128 - 1 };
            for old in 1..=h {
                let want = (old > h - kept).then_some(true);
                assert_eq!(holds(&mut c, old), want, "after block {h}: block {old}");
            }
        }
        // The program ends after the values of the next block, before its header: nothing wrong is found.
        let at = ARENA_HEADER_BYTES + c.next_slot as u64 * c.slot_bytes() + RECORD_HEADER_BYTES;
        let f = c.arena_file.as_mut().unwrap();
        f.seek(SeekFrom::Start(at)).unwrap();
        f.write_all(&[9; 256]).unwrap();
        drop(c);
        let mut c = open(MAX);
        assert_eq!(c.disk_index.len(), MAX - 1);
        for h in 37..=40 {
            assert_eq!(holds(&mut c, h), Some(true));
        }
        drop(c);
        // A file from before the limit (here: a higher one, all records in use) is cut to it.
        fs::remove_file(&path).unwrap();
        let mut c = open(100);
        for h in 1..=8 {
            c.write_arena_block(h, &block(h));
        }
        drop(c);
        let mut c = open(3);
        assert_eq!(fs::metadata(&path).unwrap().len(), size(3));
        c.write_arena_block(50, &block(50));
        assert_eq!(holds(&mut c, 50), Some(true));
        for h in c.disk_index.keys().copied().collect::<Vec<_>>() {
            assert_eq!(holds(&mut c, h), Some(true), "cut file: block {h}");
        }
        drop(c);
        let _ = fs::remove_dir_all(&dir);
    }

    /// A program started while the arena is open holds a copy of the file handle for a moment. The
    /// arena must be free for the next cache all the same.
    #[test]
    fn arena_is_free_after_drop_though_a_copy_of_the_handle_lives() {
        let dir = std::env::temp_dir().join(format!("beebit_arena_lock_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("arena.beekv");
        let open = || open_and_index_arena(&path, 7, 1, 4, 256, 5);
        let arena = open().unwrap();
        let copy = arena.0.try_clone().unwrap();
        let cache = tiny_cache(arena, 5);
        assert!(open().is_err(), "the arena must be locked while a cache uses it");
        drop(cache);
        let again = open();
        drop(copy);
        assert!(again.is_ok(), "arena still locked: {:?}", again.err());
        drop(again);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ram_lru_promotes_hits_instead_of_evicting_fifo() {
        let mut cache = RadixKvCache {
            said: SaidTexts::default(),
            arena_file: None,
            next_slot: 0,
            slots: Vec::new(),
            max_slots: 0,
            disk_index: HashMap::new(),
            model_sig: 7,
            num_layers: 1,
            kv_dim: 4,
            elems_per_block: 64,
            max_ram_blocks: 2,
            ram_blocks: HashMap::new(),
            lru: VecDeque::new(),
            disabled: false,
        };
        let cfg = ModelConfig {
            arch: String::new(),
            hidden_size: 4,
            intermediate_size: 4,
            num_layers: 1,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 4,
            q_dim: 4,
            kv_dim: 4,
            vocab_size: 256,
            rms_eps: 1e-5,
            rope_theta: 10000.0,
            max_seq_len: 32,
            train_ctx: 32,
            kv_q8: false,
            is_relu2: false,
            gelu: false,
            embed_scale: 1.0,
            attn_scale: 0.5,
            swa_window: 0,
            swa_period: 0,
            rope_theta_swa: 10000.0,
            rope_linear_scale: 1.0,
            rope_n_rot: 4,
            rope_mscale: 1.0,
            rope_orig_ctx: 0,
            rope_yarn: None,
            attn_temp_scale: 0.0,
            attn_temp_floor: 0,
            layer_dims: vec![crate::engine::LayerDims {
                num_heads: 1,
                num_kv_heads: 1,
                head_dim: 4,
                ffn: 4,
                kv_src: 0,
                recurrent: false,
            }],
            swa_layers: Vec::new(),
            rope_n_rot_swa: 0,
            v_norm: false,
            final_softcap: 0.0,
            logit_scale: 1.0,
            ple_dim: 0,
            gdn: None,
            qwen4: None,
            turbo_q4: false,
            attn_out_gate: false,
            embed_norm: false,
            rope_swa_only: false,
            post_norm_eps: 1e-5,
        };
        let mut kv = KvCache::new(&cfg);

        // Two-block prefix (32 tokens + 1 trailing token) and an unrelated block.
        let tok_ab: Vec<u32> = (0..33).collect();
        let tok_a: Vec<u32> = (0..17).collect();
        let tok_c: Vec<u32> = (200..217).collect();
        let ab_hashes = cache.block_hashes(&tok_ab);
        let (h_a, h_b) = (ab_hashes[0], ab_hashes[1]);
        let h_c = cache.block_hashes(&tok_c)[0];

        // Fill capacity with A (block 0, oldest) then B (block 1, newest).
        cache.insert_ram_lru(h_a, Arc::new(CachedBlock { kv_f16: vec![1u16; 128] }));
        cache.insert_ram_lru(h_b, Arc::new(CachedBlock { kv_f16: vec![2u16; 128] }));

        // Restoring the 2-block prefix touches B then A, keeping the start block A longest.
        let stats = cache.restore_prefix(&tok_ab, &mut kv);
        assert_eq!(stats.ram_hits, 2);

        // Inserting C must evict B, keeping A (start of the chat).
        cache.insert_ram_lru(h_c, Arc::new(CachedBlock { kv_f16: vec![3u16; 128] }));
        assert!(cache.ram_blocks.contains_key(&h_a), "start block A was evicted instead of block B");
        assert!(!cache.ram_blocks.contains_key(&h_b), "later block B should have been evicted");
        assert!(cache.ram_blocks.contains_key(&h_c));

        // Single-block hit also promotes A over C.
        let stats = cache.restore_prefix(&tok_a, &mut kv);
        assert_eq!(stats.ram_hits, 1);
        cache.insert_ram_lru(h_b, Arc::new(CachedBlock { kv_f16: vec![2u16; 128] }));
        assert!(cache.ram_blocks.contains_key(&h_a), "hot block A was evicted instead of LRU block C");
        assert!(!cache.ram_blocks.contains_key(&h_c), "cold block C should have been evicted");

        // Evicted hashes must not be re-inserted into lru.
        cache.touch_ram_lru(h_c);
        assert!(!cache.lru.contains(&h_c));
    }
}
