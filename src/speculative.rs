//! Greedy-exact Dual-Model Speculative Decoding & Prompt-Lookup Drafter.
//!
//! Combines two speculative drafting tiers (used for greedy decoding only; disabled automatically
//! when sampling with `temperature > 0` or `repeat_penalty != 1.0`):
//! 1. **Tier 1 — Prompt-Lookup Suffix Matcher:**
//!    Scans the prompt and generation history for matching 2..=4 token suffixes (code refactoring,
//!    RAG context, JSON schemas, doc editing) and drafts up to `K = 6` tokens.
//! 2. **Tier 2 — Dual-Model Adaptive Draft Engine (`--draft <small.gguf>`):**
//!    Runs a smaller draft model with adaptive speculative horizon `K` (useful primarily when the
//!    target model is much larger than the draft model, e.g. 0.6B -> 4B/8B/14B) and verifies all
//!    `K + 1` tokens inside the target model in a single batched sweep.
//!
//! Exactness note:
//! In greedy mode (`temperature == 0`), every emitted token is verified against the target model's
//! greedy argmax so output matches solo greedy decoding.

use crate::fast_head::LmHeadStrategy;
use crate::qwen3::{DecodeScratch, EngineMode, KvCache, Qwen3Engine};
use crate::threadpool::SubCorePool;

#[derive(Debug, Clone, Copy, Default)]
pub struct SpeculativeStats {
    pub verify_steps: usize,
    pub total_emitted: usize,
    pub draft_proposed: usize,
    pub draft_accepted: usize,
    pub lookup_hits: usize,
}

impl SpeculativeStats {
    pub fn tokens_per_step(&self) -> f64 {
        if self.verify_steps == 0 {
            1.0
        } else {
            self.total_emitted as f64 / self.verify_steps as f64
        }
    }

    pub fn acceptance_rate_pct(&self) -> f64 {
        if self.draft_proposed == 0 {
            0.0
        } else {
            (self.draft_accepted as f64 / self.draft_proposed as f64) * 100.0
        }
    }
}

/// Fast prompt + history suffix matcher (`< 10 us` per step).
pub fn propose_prompt_lookup(history: &[u32], max_draft: usize) -> Vec<u32> {
    let n = history.len();
    if n < 5 {
        return Vec::new();
    }
    // Prefer longer suffix matches (4 -> 3 -> 2 tokens) scanning backwards for recency!
    for ngram in (2..=4).rev() {
        if n <= ngram + 1 {
            continue;
        }
        let pat = &history[n - ngram..n];
        let mut i = n - ngram - 1;
        loop {
            if &history[i..i + ngram] == pat {
                let start = i + ngram;
                let avail = (n - start).min(max_draft);
                if avail > 0 {
                    return history[start..start + avail].to_vec();
                }
            }
            if i == 0 {
                break;
            }
            i -= 1;
        }
    }
    Vec::new()
}

/// State wrapper for an optional fast draft model paired with a large target model.
pub struct DraftModelRunner {
    pub engine: Qwen3Engine,
    pub kv: KvCache,
    pub scratch: DecodeScratch,
    pub mode: EngineMode,
    pub head_strategy: LmHeadStrategy,
    pub synced_pos: usize,
    pub draft_k: usize,
    pub cur_k: usize,
    draft_buf: Vec<u32>,
}

impl DraftModelRunner {
    pub fn new(
        engine: Qwen3Engine,
        pool: &SubCorePool,
        mode: EngineMode,
        head_strategy: LmHeadStrategy,
        draft_k: usize,
    ) -> Self {
        let kv = engine.new_kv_cache();
        let scratch = engine.new_scratch(pool);
        let k = draft_k.clamp(1, 8);
        // Draft guesses are strictly verified by the target model, so a lean Top-256 head
        // cuts draft LM-head latency with 0.0% effect on target output exactness.
        let fast_draft_head = match head_strategy {
            LmHeadStrategy::SubspaceTopK(top) => LmHeadStrategy::SubspaceTopK(top.min(256)),
            other => other,
        };
        Self {
            engine,
            kv,
            scratch,
            mode,
            head_strategy: fast_draft_head,
            synced_pos: 0,
            draft_k: k,
            cur_k: k,
            draft_buf: Vec::with_capacity(8),
        }
    }

    /// Resets and prefills the draft KV-cache to match `prompt[0..prompt.len()]` (skipping LM-head!).
    pub fn prefill_prompt(&mut self, prompt: &[u32], pool: &SubCorePool) {
        self.cur_k = self.draft_k;
        if prompt.is_empty() {
            self.synced_pos = 0;
            return;
        }
        self.engine.prefill_hidden_only(
            prompt,
            0,
            &mut self.kv,
            &mut self.scratch,
            pool,
            self.mode,
        );
        self.synced_pos = prompt.len();
    }

    /// Synchronizes any newly accepted target tokens into the draft KV-cache (without running
    /// the LM-head on sync tokens), then adaptively drafts `cur_k` candidate tokens!
    pub fn propose_from_draft(&mut self, history: &[u32], pool: &SubCorePool) -> &[u32] {
        self.draft_buf.clear();
        let target_len = history.len();
        let k_use = self.cur_k.clamp(1, 8);
        if target_len == 0 || target_len + k_use + 4 >= self.engine.cfg.max_seq_len {
            return &self.draft_buf;
        }

        // Catch up draft KV-cache for positions `[synced_pos .. cur_pos)` without running LM-head!
        let cur_pos = target_len - 1;
        let start_sync = self.synced_pos.min(cur_pos);
        if start_sync < cur_pos {
            let missing = &history[start_sync..cur_pos];
            self.engine.prefill_hidden_only(
                missing,
                start_sync,
                &mut self.kv,
                &mut self.scratch,
                pool,
                self.mode,
            );
        }

        // Feed `cur_tok = history[cur_pos]` at `cur_pos` -> draft_0, ..., up to `k_use` drafts.
        // Draft KV is updated cleanly for positions `cur_pos .. cur_pos + k_use`.
        let mut tok = history[cur_pos];
        let mut d_pos = cur_pos;
        for _ in 0..k_use {
            let (next_d, _) = self.engine.forward_token_greedy(
                tok,
                d_pos,
                &mut self.kv,
                &mut self.scratch,
                pool,
                self.mode,
                self.head_strategy,
            );
            self.draft_buf.push(next_d);
            tok = next_d;
            d_pos += 1;
        }
        self.synced_pos = cur_pos + 1;
        &self.draft_buf
    }

    /// Updates exact valid draft KV-cache prefix and adapts `cur_k` from acceptance outcome.
    ///
    /// Draft ran positions `pos .. pos + proposed`, so positions `0 .. (pos + 1 + matched).min(pos + proposed)`
    /// are guaranteed exact in `self.kv`! (When `matched == proposed`, token `draft[proposed - 1]` at
    /// `pos + proposed` has NOT been fed to draft yet, so `synced_pos = pos + proposed`.)
    #[inline]
    pub fn notify_outcome(&mut self, pos: usize, proposed: usize, matched: usize) {
        self.synced_pos = (pos + 1 + matched).min(pos + proposed);
        let max_adapt = self.draft_k.max(6).min(8);
        if proposed > 0 {
            if matched == proposed {
                self.cur_k = (self.cur_k + 1).min(max_adapt);
            } else if matched == 0 {
                self.cur_k = self.cur_k.saturating_sub(1).max(1);
            } else {
                self.cur_k = (matched + 1).clamp(2, self.draft_k);
            }
        }
    }
}

/// Runs one greedy-exact speculative verification step combining:
/// 1. Prompt-lookup suffix matcher (if matching span found in prompt/history)
/// 2. Adaptive dual-model draft engine (if `--draft` is loaded and lookup had no match)
/// 3. Target batched verification (`forward_hidden_batch_into_scratch` in one weight sweep)
#[allow(clippy::too_many_arguments)]
pub fn step_lossless_speculative(
    target: &Qwen3Engine,
    target_kv: &mut KvCache,
    target_scratch: &mut DecodeScratch,
    target_head: LmHeadStrategy,
    mut draft_runner: Option<&mut DraftModelRunner>,
    history: &[u32],
    cur_tok: u32,
    pos: usize,
    pool: &SubCorePool,
    stats: &mut SpeculativeStats,
) -> Vec<u32> {
    let lookup_drafts = propose_prompt_lookup(history, 6);
    let max_fit = target.cfg.max_seq_len.saturating_sub(pos + 3);

    let (accepted, proposed_len, used_draft_model) = if !lookup_drafts.is_empty() {
        stats.lookup_hits += 1;
        let drafts = &lookup_drafts[..lookup_drafts.len().min(max_fit)];
        let acc = target.speculative_verify_greedy(
            cur_tok,
            drafts,
            pos,
            target_kv,
            target_scratch,
            pool,
            target_head,
        );
        (acc, drafts.len(), false)
    } else if let Some(ref mut dr) = draft_runner {
        let proposed = dr.propose_from_draft(history, pool);
        let drafts = &proposed[..proposed.len().min(max_fit)];
        let acc = target.speculative_verify_greedy(
            cur_tok,
            drafts,
            pos,
            target_kv,
            target_scratch,
            pool,
            target_head,
        );
        (acc, drafts.len(), true)
    } else {
        let acc = target.speculative_verify_greedy(
            cur_tok,
            &[],
            pos,
            target_kv,
            target_scratch,
            pool,
            target_head,
        );
        (acc, 0, false)
    };

    stats.verify_steps += 1;
    stats.total_emitted += accepted.len();
    stats.draft_proposed += proposed_len;
    let matched_drafts = accepted.len().saturating_sub(1).min(proposed_len);
    stats.draft_accepted += matched_drafts;

    if let Some(dr) = draft_runner {
        if used_draft_model {
            dr.notify_outcome(pos, proposed_len, matched_drafts);
        }
    }

    accepted
}
