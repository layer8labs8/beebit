//! Pure-Rust Zero-Dependency Token Sampler (`temperature`, `top_k`, `top_p`, `min_p`,
//! `repeat_penalty`, and deterministic `seed`).
//!
//! When `SamplingParams::is_greedy()` is true (`temperature <= 0.0` and `repeat_penalty == 1.0`),
//! callers take the greedy argmax path (`FastLmHead` on CPU, `argmax_lm_head` on GPU,
//! and greedy-exact speculative decoding). When sampling is enabled (`temperature > 0.0` or
//! `repeat_penalty != 1.0`), full vocabulary logits are filtered in `O(V)` time via `select_nth`.

use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct SamplingParams {
    /// Softmax temperature. `<= 0.0` selects exact greedy argmax.
    pub temperature: f32,
    /// Keep only the top `top_k` highest-logit tokens before softmax (`0` disables top-k).
    pub top_k: usize,
    /// Nucleus sampling cumulative probability threshold (`>= 1.0` disables top-p).
    pub top_p: f32,
    /// Min-p threshold relative to the top token's probability (`<= 0.0` disables min-p).
    pub min_p: f32,
    /// Repetition penalty applied to recently generated/prompt tokens (`1.0` disables).
    pub repeat_penalty: f32,
    /// Number of recent tokens considered by `repeat_penalty`.
    pub repeat_last_n: usize,
    /// Optional deterministic RNG seed (`None` seeds from system time).
    pub seed: Option<u64>,
    /// Optional stop sequences (generation stops when output ends with any sequence).
    pub stop: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self::greedy()
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: None,
            stop: Vec::new(),
        }
    }

    /// Returns `true` when greedy argmax matches sampling
    /// (allowing `FastLmHead`, GPU argmax, and greedy-exact speculative decoding).
    #[inline]
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 && (self.repeat_penalty - 1.0).abs() < 1e-6
    }

    /// Returns `true` when sampling only depends on the top candidate tokens and therefore can
    /// safely use `FastLmHead::top_candidates_exact` (`SubspaceTopK`) instead of dense full-vocab
    /// logits.
    ///
    /// Proof: when `repeat_penalty >= 1.0`, every penalized token's logit is non-increasing
    /// (`x / r <= x` for `x > 0`, `x * r <= x` for `x <= 0`), and at most `repeat_last_n` unique
    /// history tokens are penalized. Thus the post-penalty top-`top_k` set (or top-1 when
    /// `temperature <= 0.0`) is contained inside the unpenalized top-`(top_k + repeat_last_n)`.
    #[inline]
    pub fn can_use_subspace_topk(&self) -> bool {
        if self.repeat_penalty < 1.0 - 1e-6 {
            return false;
        }
        self.temperature <= 0.0 || (self.top_k > 0 && self.top_k <= 256)
    }
}

/// Stateful deterministic sampler using SplitMix64 PRNG and reusable scratch buffers.
pub struct Sampler {
    pub params: SamplingParams,
    rng_state: u64,
    candidates: Vec<(u32, f32)>,
    seen_stamp: Vec<u32>,
    stamp: u32,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        let seed = params.seed.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x9E37_79B9_7F4A_7C15)
        });
        // Mix seed once via SplitMix64 so even seed=0 yields a well-distributed state.
        let rng_state = splitmix64_next(seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
        Self {
            params,
            rng_state,
            candidates: Vec::new(),
            seen_stamp: Vec::new(),
            stamp: 0,
        }
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = splitmix64_next(self.rng_state);
        // Upper 24 bits -> uniform float in [0.0, 1.0)
        ((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    /// Samples one token from `logits` (mutating `logits` in place for repeat penalty),
    /// returning `(token_id, original_logit)`.
    pub fn sample(&mut self, logits: &mut [f32], history: &[u32]) -> (u32, f32) {
        if logits.is_empty() {
            return (0, 0.0);
        }

        // 1. Apply repetition penalty (standard llama.cpp rule: divide positive, multiply negative).
        let rp = self.params.repeat_penalty;
        if (rp - 1.0).abs() >= 1e-6 && rp > 0.0 && self.params.repeat_last_n > 0 && !history.is_empty() {
            if self.seen_stamp.len() < logits.len() {
                self.seen_stamp.resize(logits.len(), 0);
            }
            self.stamp = self.stamp.wrapping_add(1);
            if self.stamp == 0 {
                self.seen_stamp.fill(0);
                self.stamp = 1;
            }
            let start = history.len().saturating_sub(self.params.repeat_last_n);
            for &tok in &history[start..] {
                let idx = tok as usize;
                if idx < logits.len() && self.seen_stamp[idx] != self.stamp {
                    self.seen_stamp[idx] = self.stamp;
                    if logits[idx] > 0.0 {
                        logits[idx] /= rp;
                    } else {
                        logits[idx] *= rp;
                    }
                }
            }
        }

        // 2. Greedy path (temperature <= 0.0): exact argmax over penalized logits.
        let temp = self.params.temperature;
        if temp <= 0.0 {
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_id = i as u32;
                }
            }
            return (best_id, best_val);
        }

        // 3. Gather finite candidates + apply O(V) top-k selection (or pre-filter for min-p/top-p).
        self.candidates.clear();
        self.candidates.reserve(logits.len());
        let mut max_logit = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() {
                if v > max_logit {
                    max_logit = v;
                }
                self.candidates.push((i as u32, v));
            }
        }
        if self.candidates.is_empty() {
            return (0, 0.0);
        }

        let inv_temp = 1.0 / temp;
        let top_k = if self.params.top_k > 0 && self.params.top_k < self.candidates.len() {
            self.params.top_k
        } else if self.params.min_p > 0.0 {
            // Fast O(V) pre-prune by min-p logit cutoff before sorting!
            let cutoff = max_logit + temp * self.params.min_p.ln();
            self.candidates.retain(|&(_, l)| l >= cutoff);
            if self.candidates.is_empty() {
                // Always retain the top-1 token
                let mut best_id = 0u32;
                for (i, &v) in logits.iter().enumerate() {
                    if v == max_logit {
                        best_id = i as u32;
                        break;
                    }
                }
                return (best_id, max_logit);
            }
            self.candidates.len()
        } else {
            self.candidates.len()
        };

        if top_k < self.candidates.len() {
            self.candidates
                .select_nth_unstable_by(top_k, |a, b| b.1.total_cmp(&a.1));
            self.candidates.truncate(top_k);
        }

        // Sort surviving candidates descending by logit (typically <= 40..512 items -> microseconds!).
        self.candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let top_logit = self.candidates[0].1;

        // 4. Convert to unnormalized softmax weights + apply min-p filter.
        let min_p = self.params.min_p.clamp(0.0, 1.0);
        let mut probs: Vec<(u32, f32, f32)> = Vec::with_capacity(self.candidates.len());
        let mut sum_p = 0.0f32;
        for &(id, logit) in &self.candidates {
            let p = ((logit - top_logit) * inv_temp).exp();
            if !probs.is_empty() && min_p > 0.0 && p < min_p {
                // Since candidates are sorted descending, all remaining entries also have p < min_p.
                break;
            }
            probs.push((id, logit, p));
            sum_p += p;
        }
        if probs.is_empty() || sum_p <= 0.0 {
            return self.candidates[0];
        }

        // 5. Apply top-p (nucleus) cutoff.
        let top_p = self.params.top_p;
        if top_p > 0.0 && top_p < 1.0 && probs.len() > 1 {
            let threshold = top_p * sum_p;
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for &(_, _, p) in &probs {
                cum += p;
                keep += 1;
                if cum >= threshold {
                    break;
                }
            }
            probs.truncate(keep.max(1));
            sum_p = cum;
        }

        // 6. Categorical draw from surviving distribution using deterministic RNG.
        let mut target = self.next_f32() * sum_p;
        for &(id, logit, p) in &probs {
            target -= p;
            if target <= 0.0 {
                return (id, logit);
            }
        }
        let &(id, logit, _) = probs.last().unwrap_or(&(self.candidates[0].0, self.candidates[0].1, 1.0));
        (id, logit)
    }

    /// Samples one token from a pre-shortlisted set of exact `(token_id, logit)` candidates
    /// (e.g. from `FastLmHead::top_candidates_exact`).
    ///
    /// Matches `Sampler::sample` identically whenever the post-penalty top-`top_k` (or top-1 for
    /// greedy) is contained in `candidates`.
    pub fn sample_sparse(&mut self, candidates: &mut Vec<(u32, f32)>, history: &[u32]) -> (u32, f32) {
        if candidates.is_empty() {
            return (0, 0.0);
        }

        // 1. Apply repetition penalty on the shortlisted candidates.
        let rp = self.params.repeat_penalty;
        if (rp - 1.0).abs() >= 1e-6 && rp > 0.0 && self.params.repeat_last_n > 0 && !history.is_empty() {
            let start = history.len().saturating_sub(self.params.repeat_last_n);
            let recent = &history[start..];
            let max_id = candidates
                .iter()
                .map(|&(id, _)| id as usize)
                .chain(recent.iter().map(|&id| id as usize))
                .max()
                .unwrap_or(0);
            if self.seen_stamp.len() <= max_id {
                self.seen_stamp.resize(max_id + 1, 0);
            }
            self.stamp = self.stamp.wrapping_add(1);
            if self.stamp == 0 {
                self.seen_stamp.fill(0);
                self.stamp = 1;
            }
            for &tok in recent {
                self.seen_stamp[tok as usize] = self.stamp;
            }
            for (id, logit) in candidates.iter_mut() {
                if self.seen_stamp[*id as usize] == self.stamp {
                    if *logit > 0.0 {
                        *logit /= rp;
                    } else {
                        *logit *= rp;
                    }
                }
            }
        }

        // 2. Greedy path (temperature <= 0.0): exact argmax over penalized candidates.
        let temp = self.params.temperature;
        if temp <= 0.0 {
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for &(id, v) in candidates.iter() {
                if v > best_val || (v == best_val && id < best_id) {
                    best_val = v;
                    best_id = id;
                }
            }
            return (best_id, best_val);
        }

        // 3. Filter finite candidates & apply top_k truncation (matching `sample`).
        candidates.retain(|&(_, v)| v.is_finite());
        if candidates.is_empty() {
            return (0, 0.0);
        }

        let inv_temp = 1.0 / temp;
        let top_k = if self.params.top_k > 0 && self.params.top_k < candidates.len() {
            self.params.top_k
        } else {
            candidates.len()
        };
        if top_k < candidates.len() {
            candidates.select_nth_unstable_by(top_k, |a, b| b.1.total_cmp(&a.1));
            candidates.truncate(top_k);
        }
        candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let top_logit = candidates[0].1;
        let min_p = self.params.min_p.clamp(0.0, 1.0);
        let mut probs: Vec<(u32, f32, f32)> = Vec::with_capacity(candidates.len());
        let mut sum_p = 0.0f32;
        for &(id, logit) in candidates.iter() {
            let p = ((logit - top_logit) * inv_temp).exp();
            if !probs.is_empty() && min_p > 0.0 && p < min_p {
                break;
            }
            probs.push((id, logit, p));
            sum_p += p;
        }
        if probs.is_empty() || sum_p <= 0.0 {
            return candidates[0];
        }

        let top_p = self.params.top_p;
        if top_p > 0.0 && top_p < 1.0 && probs.len() > 1 {
            let threshold = top_p * sum_p;
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for &(_, _, p) in &probs {
                cum += p;
                keep += 1;
                if cum >= threshold {
                    break;
                }
            }
            probs.truncate(keep.max(1));
            sum_p = cum;
        }

        let mut target = self.next_f32() * sum_p;
        for &(id, logit, p) in &probs {
            target -= p;
            if target <= 0.0 {
                return (id, logit);
            }
        }
        let &(id, logit, _) = probs.last().unwrap_or(&(candidates[0].0, candidates[0].1, 1.0));
        (id, logit)
    }
}

#[inline]
fn splitmix64_next(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
