//! Greedy-exact Dual-Model Speculative Decoding & Prompt-Lookup Drafter.
//!
//! Combines two speculative drafting tiers (greedy decoding, and sampled replies when a draft model
//! is loaded):
//! 1. **Tier 1 — Prompt-Lookup Suffix Matcher:**
//!    Scans the prompt and generation history for matching 3..=4 token suffixes (code refactoring,
//!    RAG context, JSON schemas, doc editing) and drafts up to [`LOOKUP_MAX`] tokens. How many is
//!    decided at every step from what a larger step costs on this computer ([`StepCost`]) and how
//!    often such copies have held in this reply ([`CopyOdds`]).
//! 2. **Tier 2 — Dual-Model Adaptive Draft Engine (`--draft <small.gguf>`):**
//!    Runs a smaller draft model with adaptive speculative horizon `K` (useful primarily when the
//!    target model is much larger than the draft model, e.g. 0.6B -> 4B/8B/14B) and verifies all
//!    `K + 1` tokens inside the target model in a single batched sweep.
//!
//! Exactness note:
//! In greedy mode (`temperature == 0`), every emitted token is verified against the target model's
//! greedy argmax so output matches solo greedy decoding. When sampling, every token is drawn from the
//! target model by the caller's sampler and drafts only decide how many positions run together, so
//! the output distribution (and the text, for a fixed seed) does not change.

use crate::fast_head::LmHeadStrategy;
use crate::engine::{DecodeScratch, EngineMode, KvCache, Engine};
use crate::sampler::Sampler;
use crate::threadpool::SubCorePool;
use crate::tokenizer::BpeTokenizer;

#[derive(Debug, Clone, Copy, Default)]
pub struct SpeculativeStats {
    pub verify_steps: usize,
    pub total_emitted: usize,
    pub draft_proposed: usize,
    pub draft_accepted: usize,
    pub lookup_hits: usize,
    odds: CopyOdds,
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

/// Most tokens copied from earlier text in one step.
pub const LOOKUP_MAX: usize = 8;

/// What a step over several tokens costs on this computer, measured while replies are generated.
/// Where RAM is the slow part, the weights are read once for all tokens and extra ones are nearly
/// free; where the cores are the slow part, each costs almost a full step.
#[derive(Debug, Clone)]
pub struct StepCost {
    /// Seconds of a one-token step (0 = not measured yet).
    one: f64,
    ones: usize,
    /// Larger steps since the last one-token step.
    since_one: usize,
    /// Cost of each token after the first in a step over `n` tokens, in one-token steps.
    extra: [f64; LOOKUP_MAX + 2],
    seen: [bool; LOOKUP_MAX + 2],
}

impl Default for StepCost {
    fn default() -> Self {
        Self {
            one: 0.0,
            ones: 0,
            since_one: 0,
            extra: [Self::EXTRA_GUESS; LOOKUP_MAX + 2],
            seen: [false; LOOKUP_MAX + 2],
        }
    }
}

impl StepCost {
    /// Assumed until measured.
    const EXTRA_GUESS: f64 = 0.5;

    /// Cost of a step over `n` tokens, in one-token steps.
    fn of(&self, n: usize) -> f64 {
        1.0 + n.saturating_sub(1) as f64 * self.extra[n.min(LOOKUP_MAX + 1)]
    }

    /// The one-token time grows with the context, so it is measured again now and then.
    fn needs_one(&self) -> bool {
        self.ones == 0 || self.since_one >= 48
    }

    fn record(&mut self, n: usize, secs: f64) {
        if n == 1 {
            self.ones += 1;
            self.since_one = 0;
            // The first steps may still be loading memory; later a stall counts at most double.
            self.one = match self.ones {
                1 => secs,
                2 | 3 => self.one.min(secs),
                _ => self.one + 0.15 * (secs.min(2.0 * self.one) - self.one),
            };
            // Slowly forget: a stall during a larger step must not rule such steps out for good.
            for e in &mut self.extra {
                *e += 0.004 * (Self::EXTRA_GUESS - *e);
            }
        } else if self.one > 0.0 && n < self.extra.len() {
            self.since_one += 1;
            let x = ((secs / self.one - 1.0) / (n - 1) as f64).clamp(0.0, 1.5);
            self.seen[n] = true;
            for (m, e) in self.extra.iter_mut().enumerate() {
                if m == n || !self.seen[m] {
                    *e += 0.3 * (x - *e);
                }
            }
        }
    }
}

/// How often the next token really was the one that followed the same words earlier, by how many
/// tokens before it matched. Learned at every step, also when nothing was guessed.
#[derive(Debug, Clone, Copy)]
struct CopyOdds([(f64, f64); 4]);

impl Default for CopyOdds {
    fn default() -> Self {
        // `(held, tried)`: a weak first opinion.
        Self([(1.0, 4.0), (1.8, 4.0), (2.8, 4.0), (3.5, 4.0)])
    }
}

impl CopyOdds {
    fn class(matched: usize) -> usize {
        match matched {
            0..=3 => 0,
            4..=5 => 1,
            6..=9 => 2,
            _ => 3,
        }
    }

    fn of(&self, matched: usize) -> f64 {
        let (held, tried) = self.0[Self::class(matched)];
        held / tried
    }

    fn record(&mut self, matched: usize, held: bool) {
        let c = &mut self.0[Self::class(matched)];
        // Remembers about the last 30 tries.
        *c = (c.0 * 0.97 + held as u8 as f64, c.1 * 0.97 + 1.0);
    }
}

/// How many of `avail` copied tokens to run together with the current one: the number with the most
/// tokens per second, 0 unless that beats plain decoding by a clear margin.
fn guess_len(cost: &StepCost, odds: &CopyOdds, matched: usize, avail: usize) -> usize {
    let (mut best, mut best_rate) = (0, 1.05);
    let (mut p, mut tokens) = (1.0, 1.0);
    for k in 1..=avail.min(LOOKUP_MAX) {
        p *= odds.of(matched + k - 1);
        tokens += p;
        let rate = tokens / cost.of(k + 1);
        if rate > best_rate {
            (best, best_rate) = (k, rate);
        }
    }
    best
}

/// Whether replies may be generated in speculative steps. On the CPU this needs no second model:
/// guesses are copied from earlier text (`BEEBIT_LOOKUP=0` turns that off). `opted_in` is
/// `--mode speculative` or a draft model. Recurrent models cannot take back a wrong guess, streamed
/// layers have no batched path, and sampled replies on the GPU decode token by token.
pub fn can_speculate(engine: &Engine, is_greedy: bool, opted_in: bool) -> bool {
    if engine.cfg.gdn.is_some() {
        return false;
    }
    if engine.gpu_layers > 0 {
        return is_greedy && opted_in;
    }
    static LOOKUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let lookup = *LOOKUP.get_or_init(|| std::env::var("BEEBIT_LOOKUP").map_or(true, |v| v != "0"));
    opted_in || (lookup && engine.layers_in_memory())
}

/// Fast prompt + history suffix matcher: the tokens that followed the latest earlier copy of the
/// last words, and how many tokens before them match (counted up to 16).
pub fn propose_prompt_lookup(history: &[u32], max_draft: usize) -> (Vec<u32>, usize) {
    let n = history.len();
    if n < 5 {
        return (Vec::new(), 0);
    }
    // Prefer longer suffix matches (4 -> 3 tokens) scanning backwards for recency!
    // Two equal tokens are too common in plain prose to be worth a guess.
    for ngram in (3..=4).rev() {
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
                    let more = (0..i.min(16 - ngram)).take_while(|&j| history[i - 1 - j] == history[n - ngram - 1 - j]);
                    return (history[start..start + avail].to_vec(), ngram + more.count());
                }
            }
            if i == 0 {
                break;
            }
            i -= 1;
        }
    }
    (Vec::new(), 0)
}

/// State wrapper for an optional fast draft model paired with a large target model.
pub struct DraftModelRunner {
    pub engine: Engine,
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
        mut engine: Engine,
        pool: &SubCorePool,
        mode: EngineMode,
        head_strategy: LmHeadStrategy,
        draft_k: usize,
    ) -> Self {
        engine.fast_head.trust_sketch = true;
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
        // Models of one family may pad their vocabulary differently.
        let vocab = self.engine.cfg.vocab_size as u32;
        if history[self.synced_pos.min(target_len)..].iter().any(|&t| t >= vocab) {
            return &self.draft_buf;
        }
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

/// Checks that `draft` can guess for a model using `target_tok`: both must number words the same
/// way, and the draft must be able to take back wrong guesses.
pub fn check_draft_model(draft: &Engine, draft_tok: &BpeTokenizer, target_tok: &BpeTokenizer) -> Result<(), String> {
    if draft.cfg.gdn.is_some() {
        return Err(format!("{} models cannot be used as a draft model", draft.cfg.arch));
    }
    let n = draft_tok.id_to_token.len().min(target_tok.id_to_token.len());
    let same = (0..n).filter(|&i| draft_tok.id_to_token[i] == target_tok.id_to_token[i]).count();
    // A few special tokens may be renamed between versions of a family (Qwen2.5 and Qwen3).
    if n == 0 || same + n / 100 < n {
        return Err("the draft model uses another vocabulary; pick a small model of the same family".into());
    }
    Ok(())
}

/// Runs one greedy-exact speculative step: [`step_speculative`] without a sampler.
#[allow(clippy::too_many_arguments)]
pub fn step_lossless_speculative(
    target: &Engine,
    target_kv: &mut KvCache,
    target_scratch: &mut DecodeScratch,
    target_head: LmHeadStrategy,
    draft_runner: Option<&mut DraftModelRunner>,
    history: &[u32],
    cur_tok: u32,
    pos: usize,
    pool: &SubCorePool,
    stats: &mut SpeculativeStats,
) -> Vec<u32> {
    step_speculative(
        target, target_kv, target_scratch, target_head, draft_runner, history, cur_tok, pos, pool, stats, None,
    )
}

/// Runs one speculative step combining:
/// 1. Prompt-lookup suffix matcher (if matching span found in prompt/history)
/// 2. Adaptive dual-model draft engine (if `--draft` is loaded and lookup had no match)
/// 3. Target batched verification (`forward_hidden_batch_into_scratch` in one weight sweep),
///    by greedy argmax or, with `sampler`, by sampling each position
#[allow(clippy::too_many_arguments)]
pub fn step_speculative(
    target: &Engine,
    target_kv: &mut KvCache,
    target_scratch: &mut DecodeScratch,
    target_head: LmHeadStrategy,
    mut draft_runner: Option<&mut DraftModelRunner>,
    history: &[u32],
    cur_tok: u32,
    pos: usize,
    pool: &SubCorePool,
    stats: &mut SpeculativeStats,
    sampler: Option<&mut Sampler>,
) -> Vec<u32> {
    let vocab = target.cfg.vocab_size as u32;
    let usable = |d: &mut Vec<u32>| {
        let known = d.iter().position(|&t| t >= vocab).unwrap_or(d.len());
        d.truncate(target.cfg.max_seq_len.saturating_sub(pos + 3).min(known));
    };
    let (mut copied, matched) = propose_prompt_lookup(history, LOOKUP_MAX);
    usable(&mut copied);
    let plain = target_scratch.step_cost.needs_one();
    let k = if plain { 0 } else { guess_len(&target_scratch.step_cost, &stats.odds, matched, copied.len()) };
    let mut drafts = copied[..k].to_vec();
    let mut used_draft_model = false;
    if k > 0 {
        stats.lookup_hits += 1;
    } else if let (Some(dr), false) = (draft_runner.as_mut(), plain) {
        drafts = dr.propose_from_draft(history, pool).to_vec();
        usable(&mut drafts);
        used_draft_model = true;
    }

    let t0 = std::time::Instant::now();
    let accepted = match sampler {
        Some(s) => target.speculative_verify_sampled(
            cur_tok, &drafts, pos, target_kv, target_scratch, pool, target_head, s, history,
        ),
        None => target.speculative_verify_greedy(cur_tok, &drafts, pos, target_kv, target_scratch, pool, target_head),
    };

    target_scratch.step_cost.record(1 + drafts.len(), t0.elapsed().as_secs_f64());
    for (i, (got, copy)) in accepted.iter().zip(&copied).enumerate() {
        stats.odds.record(matched + i, got == copy);
        if got != copy {
            break;
        }
    }

    stats.verify_steps += 1;
    stats.total_emitted += accepted.len();
    stats.draft_proposed += drafts.len();
    let matched_drafts = accepted.len().saturating_sub(1).min(drafts.len());
    stats.draft_accepted += matched_drafts;

    if let (Some(dr), true) = (draft_runner, used_draft_model) {
        dr.notify_outcome(pos, drafts.len(), matched_drafts);
    }
    accepted
}

#[cfg(test)]
mod lookup_tests {
    use super::*;

    /// A computer whose step over `n` tokens takes `1 + (n - 1) * extra` one-token steps.
    fn measured(extra: f64) -> StepCost {
        let mut c = StepCost::default();
        for _ in 0..20 {
            c.record(1, 0.1);
            for n in 2..=LOOKUP_MAX + 1 {
                c.record(n, 0.1 * (1.0 + (n - 1) as f64 * extra));
            }
        }
        c
    }

    fn odds(held: bool) -> CopyOdds {
        let mut o = CopyOdds::default();
        for i in 0..200 {
            o.record(3 + i % 12, held);
        }
        o
    }

    #[test]
    fn guesses_only_where_they_pay() {
        let (ram_bound, core_bound) = (measured(0.1), measured(0.97));
        assert_eq!(guess_len(&ram_bound, &odds(true), 12, 8), 8, "nearly free and always right");
        assert_eq!(guess_len(&ram_bound, &odds(false), 12, 8), 0, "always wrong");
        assert_eq!(guess_len(&core_bound, &odds(true), 12, 8), 0, "a guess costs as much as a step");
        assert_eq!(guess_len(&ram_bound, &odds(true), 12, 0), 0, "nothing to copy");
        // Copies that hold half the time pay on the first computer and not at cost 0.6.
        let mut half = CopyOdds::default();
        for i in 0..400 {
            half.record(3 + (i / 2) % 12, i % 2 == 0);
        }
        assert!((1..=4).contains(&guess_len(&ram_bound, &half, 12, 8)));
        assert_eq!(guess_len(&measured(0.6), &half, 12, 8), 0);
    }

    #[test]
    fn one_stall_does_not_stop_guessing_for_good() {
        let mut c = measured(0.1);
        for n in 2..=LOOKUP_MAX + 1 {
            for _ in 0..10 {
                c.record(n, 60.0);
            }
        }
        assert_eq!(guess_len(&c, &odds(true), 12, 8), 0);
        let steps = (0..2000).position(|_| {
            c.record(1, 0.1);
            guess_len(&c, &odds(true), 12, 8) > 0
        });
        assert!(steps.is_some_and(|s| s < 400), "{steps:?}");
    }

    #[test]
    fn lookup_finds_the_latest_repeat() {
        assert_eq!(propose_prompt_lookup(&[1, 2, 3, 9, 1, 2, 3, 7, 8, 1, 2, 3], 2), (vec![7, 8], 3));
        assert_eq!(propose_prompt_lookup(&[1, 2, 3, 4, 5, 6, 8, 1, 2, 3, 4, 5, 6], 1), (vec![8], 6));
        assert!(propose_prompt_lookup(&[5, 6, 1, 4, 5, 6], 4).0.is_empty(), "two tokens are not enough");
    }
}
