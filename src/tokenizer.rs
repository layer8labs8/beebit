//! Pure-Rust GPT-2 / Qwen3 Byte-Level BPE Tokenizer loaded directly from GGUF metadata.

use crate::gguf::{GgufFile, MetadataValue};
use crate::unicode_tables::{LETTER_RANGES, LOWER_RANGES, MARK_RANGES, NUMBER_RANGES, UPPER_RANGES};
use std::collections::HashMap;
use std::io;

/// Pre-tokenizer flavour, chosen from GGUF `tokenizer.ggml.pre` (same names as llama.cpp).
///
/// Both use the regex
/// `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,K}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// with `K = 1` (Qwen2) or `K = 3` (Llama 3). Llama 3 also looks a whole pre-token up in the
/// vocabulary before applying merges (llama.cpp `ignore_merges`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizer {
    Qwen2,
    /// Qwen3.5: Qwen2 with combining marks (`\p{M}`) counted as letters.
    Qwen35,
    Llama3,
    /// GPT-4o (Phi-4): words split on case, contractions after the word, `\p{N}{1,3}`.
    Gpt4o,
    /// Tekken (Mistral Nemo, Small 3, Ministral 3): GPT-4o words without contractions, one digit
    /// per pre-token, whole pre-tokens looked up before merges.
    Tekken,
}

impl PreTokenizer {
    fn from_gguf_name(name: Option<&str>, arch: Option<&str>) -> Self {
        match name {
            Some("qwen2") | Some("deepseek-r1-qwen") => Self::Qwen2,
            Some("qwen35") => Self::Qwen35,
            Some("llama3") | Some("llama-v3") | Some("llama-bpe") | Some("falcon3") => Self::Llama3,
            Some("gpt-4o") => Self::Gpt4o,
            Some("tekken") | Some("pixtral") => Self::Tekken,
            other => {
                let guess = if arch.is_some_and(|a| a.starts_with("qwen")) { Self::Qwen2 } else { Self::Llama3 };
                eprintln!(
                    "[BeeBit] warning: unknown tokenizer.ggml.pre {:?}, using {:?} pre-tokenizer",
                    other, guess
                );
                guess
            }
        }
    }

    fn max_digits(self) -> usize {
        match self {
            Self::Qwen2 | Self::Qwen35 | Self::Tekken => 1,
            Self::Llama3 | Self::Gpt4o => 3,
        }
    }

    fn ignore_merges(self) -> bool {
        matches!(self, Self::Llama3 | Self::Tekken)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplateFamily {
    BitNet,
    DeepSeekR1,
    Qwen3,
    ChatMl,
    Llama3,
    Gemma,
    /// Gemma 4: `<|turn>role\ncontent<turn|>\n`, the system prompt in its own turn.
    Gemma4,
    Phi3,
    /// Phi-4-mini: `<|role|>content<|end|>` with no newlines.
    Phi4,
    MistralInst,
}

pub struct BpeTokenizer {
    pub pre: PreTokenizer,
    pub id_to_token: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub merge_ranks: HashMap<(String, String), usize>,
    pub special_tokens: Vec<(String, u32)>,
    pub byte_to_char: [char; 256],
    pub char_to_byte: HashMap<char, u8>,
    pub bos_token_id: Option<u32>,
    pub add_bos_token: bool,
    /// GGUF `tokenizer.ggml.add_eos_token` (set by embedding models such as Qwen3-Embedding).
    pub add_eos_token: bool,
    pub eos_token_id: u32,
    pub eot_token_id: u32,
    pub stop_tokens: Vec<u32>,
    pub chat_template: Option<String>,
    /// Set for SentencePiece vocabularies (GGUF `tokenizer.ggml.model == "llama"` with scores,
    /// e.g. Gemma); `encode`/`decode_bytes` then follow llama.cpp's SPM tokenizer.
    pub spm: Option<SpmVocab>,
}

/// SentencePiece (llama.cpp `LLAMA_VOCAB_TYPE_SPM`) data.
pub struct SpmVocab {
    scores: Vec<f32>,
    token_type: Vec<i32>,
    /// Control, user-defined and unknown tokens matched in raw text, by first char, longest first.
    specials: HashMap<char, Vec<(String, u32)>>,
    byte_tokens: [Option<u32>; 256],
    add_space_prefix: bool,
    /// Gemma 4: SentencePiece-style text (`▁` for spaces, `<0xXX>` byte fallback) but pieces
    /// join by BPE merge rank instead of score (llama.cpp `LLAMA_VOCAB_PRE_TYPE_GEMMA4`).
    bpe: bool,
}

const SPM_TYPE_CONTROL: i32 = 3;
const SPM_TYPE_USER_DEFINED: i32 = 4;
const SPM_TYPE_UNKNOWN: i32 = 2;
const SPM_TYPE_BYTE: i32 = 6;

impl SpmVocab {
    fn from_gguf(gguf: &GgufFile, id_to_token: &[String]) -> Option<Self> {
        let model = gguf.metadata.get("tokenizer.ggml.model").and_then(|v| v.as_str());
        let bpe = model == Some("gemma4");
        let is_spm = model == Some("llama") && !gguf.metadata.contains_key("tokenizer.ggml.merges");
        if !is_spm && !bpe {
            return None;
        }
        let scores = match gguf.metadata.get("tokenizer.ggml.scores") {
            Some(MetadataValue::ArrayF32(v)) => v.clone(),
            _ if bpe => Vec::new(),
            _ => return None,
        };
        let token_type = match gguf.metadata.get("tokenizer.ggml.token_type") {
            Some(MetadataValue::ArrayI32(v)) => v.clone(),
            _ => vec![1; id_to_token.len()],
        };
        let mut specials: HashMap<char, Vec<(String, u32)>> = HashMap::new();
        let mut byte_tokens = [None; 256];
        for (id, tok) in id_to_token.iter().enumerate() {
            let t = token_type.get(id).copied().unwrap_or(1);
            if matches!(t, SPM_TYPE_CONTROL | SPM_TYPE_USER_DEFINED | SPM_TYPE_UNKNOWN) {
                if let Some(c) = tok.chars().next() {
                    specials.entry(c).or_default().push((tok.clone(), id as u32));
                }
            }
            if t == SPM_TYPE_BYTE {
                if let Some(v) = tok
                    .strip_prefix("<0x")
                    .and_then(|h| h.strip_suffix('>'))
                    .and_then(|h| u8::from_str_radix(h, 16).ok())
                {
                    byte_tokens[v as usize] = Some(id as u32);
                }
            }
        }
        for list in specials.values_mut() {
            list.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        }
        let add_space_prefix = gguf
            .metadata
            .get("tokenizer.ggml.add_space_prefix")
            .and_then(|v| v.as_bool())
            // llama.cpp: SentencePiece vocabularies add the prefix by default, BPE ones (Gemma 4) do not.
            .unwrap_or(!bpe);
        Some(Self { scores, token_type, specials, byte_tokens, add_space_prefix, bpe })
    }
}

impl BpeTokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> io::Result<Self> {
        let id_to_token = match gguf.metadata.get("tokenizer.ggml.tokens") {
            Some(MetadataValue::ArrayString(v)) => v.clone(),
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Missing tokenizer.ggml.tokens in GGUF metadata",
                ))
            }
        };

        let mut token_to_id = HashMap::with_capacity(id_to_token.len());
        for (i, tok) in id_to_token.iter().enumerate() {
            token_to_id.entry(tok.clone()).or_insert(i as u32);
        }

        let mut merge_ranks = HashMap::new();
        if let Some(MetadataValue::ArrayString(merges)) = gguf.metadata.get("tokenizer.ggml.merges")
        {
            merge_ranks.reserve(merges.len());
            for (rank, line) in merges.iter().enumerate() {
                if let Some((a, b)) = line.split_once(' ') {
                    merge_ranks.insert((a.to_string(), b.to_string()), rank);
                }
            }
        }

        // Collect all added/control special tokens (<|im_start|>, <|im_end|>, <｜User｜>, <start_of_turn>, etc.)
        let mut special_tokens = Vec::new();
        for (id, s) in id_to_token.iter().enumerate() {
            let is_qwen_special = id >= 151643 && s.starts_with('<') && s.ends_with('>');
            let is_tagged_special = (s.starts_with("<|") && s.ends_with("|>"))
                || (s.starts_with("<｜") && s.ends_with("｜>"));
            if (is_qwen_special || is_tagged_special) && s.len() >= 3 {
                special_tokens.push((s.clone(), id as u32));
            }
        }
        if let Some(MetadataValue::ArrayI32(types)) =
            gguf.metadata.get("tokenizer.ggml.token_type")
        {
            for (id, &t) in types.iter().enumerate() {
                if (t == 3 || t == 4) && id < id_to_token.len() {
                    let s = &id_to_token[id];
                    // Control tokens (3) have any shape: Mistral's are `[INST]`, `[SYSTEM_PROMPT]`, ...
                    if s.len() >= 3 && (t == 3 || (s.starts_with('<') && s.ends_with('>'))) {
                        let pair = (s.clone(), id as u32);
                        if !special_tokens.contains(&pair) {
                            special_tokens.push(pair);
                        }
                    }
                }
            }
        }
        // Sort longest first so greedy matching never splits longer tags
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let bos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32());
        let add_bos_token_meta = gguf
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool());

        let add_eos_token = gguf
            .metadata
            .get("tokenizer.ggml.add_eos_token")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let eos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(151645);
        let eot_token_id = token_to_id
            .get("<|eot_id|>")
            .or_else(|| token_to_id.get("<|im_end|>"))
            .or_else(|| token_to_id.get("<end_of_turn>"))
            .or_else(|| token_to_id.get("<turn|>"))
            .or_else(|| token_to_id.get("<｜end▁of▁sentence｜>"))
            .or_else(|| token_to_id.get("<|end|>"))
            .or_else(|| token_to_id.get("<|endoftext|>"))
            .copied()
            .unwrap_or(eos_token_id);

        let mut stop_tokens = vec![eos_token_id, eot_token_id];
        for cand in [
            "<|im_end|>",
            "<|endoftext|>",
            "<|eot_id|>",
            "<|eom_id|>",
            "<|end_of_text|>",
            "<end_of_turn>",
            "<turn|>",
            "<｜end▁of▁sentence｜>",
            "<|end|>",
            "</s>",
        ] {
            if let Some(&id) = token_to_id.get(cand) {
                if !stop_tokens.contains(&id) {
                    stop_tokens.push(id);
                }
            }
        }

        let chat_template = gguf
            .metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        let spm = SpmVocab::from_gguf(gguf, &id_to_token);
        let pre = if spm.is_some() {
            PreTokenizer::Llama3
        } else {
            PreTokenizer::from_gguf_name(
                gguf.metadata.get("tokenizer.ggml.pre").and_then(|v| v.as_str()),
                gguf.metadata.get("general.architecture").and_then(|v| v.as_str()),
            )
        };
        let mut token_to_id = token_to_id;
        if spm.is_some() {
            // llama.cpp keeps the last id of a repeated piece.
            for (i, tok) in id_to_token.iter().enumerate() {
                token_to_id.insert(tok.clone(), i as u32);
            }
        }
        // Like llama.cpp: explicit metadata wins, otherwise Llama 3 adds BOS by default.
        let add_bos_token = add_bos_token_meta.unwrap_or(pre == PreTokenizer::Llama3);

        Ok(Self {
            pre,
            id_to_token,
            token_to_id,
            merge_ranks,
            special_tokens,
            byte_to_char,
            char_to_byte,
            bos_token_id,
            add_bos_token,
            add_eos_token,
            eos_token_id,
            eot_token_id,
            stop_tokens,
            chat_template,
            spm,
        })
    }

    /// Detects the exact chat template family from GGUF `tokenizer.chat_template`, vocabulary tokens, and `arch`.
    pub fn detect_chat_family(&self, arch: &str) -> ChatTemplateFamily {
        if arch.starts_with("bitnet") {
            return ChatTemplateFamily::BitNet;
        }
        if let Some(ref tpl) = self.chat_template {
            if tpl.contains("<｜User｜>") || tpl.contains("<｜Assistant｜>") {
                return ChatTemplateFamily::DeepSeekR1;
            }
            if tpl.contains("<|start_header_id|>") {
                return ChatTemplateFamily::Llama3;
            }
            if tpl.contains("<start_of_turn>") {
                return ChatTemplateFamily::Gemma;
            }
            if tpl.contains("<|turn>") {
                return ChatTemplateFamily::Gemma4;
            }
            if tpl.contains("'<|' + message['role'] + '|>' + message['content']") {
                return ChatTemplateFamily::Phi4;
            }
            if tpl.contains("<|user|>") && tpl.contains("<|end|>") {
                return ChatTemplateFamily::Phi3;
            }
            if tpl.contains("<|im_start|>") {
                // Only a model with a thinking switch gets the empty think block. Not by `arch`: after
                // that block Qwen3-Coder ends the reply at once. Not by `<think>`: Qwen3 2507 files
                // name it for old replies only.
                if tpl.contains("enable_thinking") {
                    return ChatTemplateFamily::Qwen3;
                }
                return ChatTemplateFamily::ChatMl;
            }
            if tpl.contains("[INST]") {
                return ChatTemplateFamily::MistralInst;
            }
        }
        // Fallback by vocabulary & architecture when `tokenizer.chat_template` is absent
        if self.token_to_id.contains_key("<｜User｜>") {
            ChatTemplateFamily::DeepSeekR1
        } else if arch.starts_with("qwen3") {
            ChatTemplateFamily::Qwen3
        } else if arch.starts_with("qwen") || self.token_to_id.contains_key("<|im_start|>") {
            ChatTemplateFamily::ChatMl
        } else if arch == "gemma4" || self.token_to_id.contains_key("<|turn>") {
            ChatTemplateFamily::Gemma4
        } else if arch.starts_with("gemma") || self.token_to_id.contains_key("<start_of_turn>") {
            ChatTemplateFamily::Gemma
        } else if self.token_to_id.contains_key("<|start_header_id|>") {
            ChatTemplateFamily::Llama3
        } else if self.token_to_id.contains_key("<|user|>") && self.token_to_id.contains_key("<|end|>") {
            ChatTemplateFamily::Phi3
        } else if arch == "llama" {
            ChatTemplateFamily::MistralInst
        } else {
            ChatTemplateFamily::ChatMl
        }
    }

    /// Formats `(role, content)` chat turns into the model family's native prompt string.
    pub fn format_chat_messages(&self, arch: &str, messages: &[(String, String)]) -> String {
        let mut out = String::new();
        match self.detect_chat_family(arch) {
            ChatTemplateFamily::BitNet => {
                out.push_str("<|begin_of_text|>");
                for (role, content) in messages {
                    let cap = if role.eq_ignore_ascii_case("system") {
                        "System"
                    } else if role.eq_ignore_ascii_case("assistant") {
                        "Assistant"
                    } else {
                        "User"
                    };
                    out.push_str(&format!("{cap}: {}<|eot_id|>", content.trim()));
                }
                out.push_str("Assistant: ");
            }
            ChatTemplateFamily::DeepSeekR1 => {
                out.push_str("<｜begin▁of▁sentence｜>");
                for (role, content) in messages {
                    if role.eq_ignore_ascii_case("system") {
                        out.push_str(content);
                    } else if role.eq_ignore_ascii_case("assistant") {
                        out.push_str(&format!("<｜Assistant｜>{content}<｜end▁of▁sentence｜>"));
                    } else {
                        out.push_str(&format!("<｜User｜>{content}"));
                    }
                }
                out.push_str("<｜Assistant｜>");
            }
            ChatTemplateFamily::Qwen3 => {
                // An earlier reply keeps the empty think block it was written after: the chat so
                // far is then the same text, and the next question does not read the reply again.
                for (role, content) in messages {
                    let block = if role == "assistant" && !content.trim_start().starts_with("<think>") {
                        "<think>\n\n</think>\n\n"
                    } else {
                        ""
                    };
                    out.push_str(&format!("<|im_start|>{role}\n{block}{content}<|im_end|>\n"));
                }
                out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
            }
            ChatTemplateFamily::ChatMl => {
                for (role, content) in messages {
                    out.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
                }
                out.push_str("<|im_start|>assistant\n");
            }
            ChatTemplateFamily::Llama3 => {
                out.push_str("<|begin_of_text|>");
                for (role, content) in messages {
                    out.push_str(&format!(
                        "<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"
                    ));
                }
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
            ChatTemplateFamily::Gemma => {
                out.push_str("<bos>");
                let mut pending_sys: Option<&str> = None;
                for (role, content) in messages {
                    if role.eq_ignore_ascii_case("system") {
                        pending_sys = Some(content.as_str());
                    } else if role.eq_ignore_ascii_case("assistant") || role.eq_ignore_ascii_case("model") {
                        out.push_str(&format!("<start_of_turn>model\n{content}<end_of_turn>\n"));
                    } else {
                        out.push_str("<start_of_turn>user\n");
                        if let Some(sys) = pending_sys.take() {
                            out.push_str(sys);
                            out.push_str("\n\n");
                        }
                        out.push_str(content);
                        out.push_str("<end_of_turn>\n");
                    }
                }
                out.push_str("<start_of_turn>model\n");
            }
            ChatTemplateFamily::Gemma4 => {
                out.push_str("<bos>");
                let mut rest = messages;
                if let Some((role, content)) = messages.first() {
                    if role.eq_ignore_ascii_case("system") {
                        out.push_str(&format!("<|turn>system\n{}<turn|>\n", content.trim()));
                        rest = &messages[1..];
                    }
                }
                for (role, content) in rest {
                    if role.eq_ignore_ascii_case("assistant") || role.eq_ignore_ascii_case("model") {
                        // Earlier thinking is not shown back to the model.
                        let answer = match content.find("</think>") {
                            Some(e) if content.trim_start().starts_with("<think>") => &content[e + "</think>".len()..],
                            _ => content.as_str(),
                        };
                        out.push_str(&format!("<|turn>model\n{}<turn|>\n", answer.trim()));
                    } else {
                        let r = if role.eq_ignore_ascii_case("system") { "system" } else { "user" };
                        out.push_str(&format!("<|turn>{r}\n{}<turn|>\n", content.trim()));
                    }
                }
                out.push_str("<|turn>model\n");
                // The 12B and 26B files close an empty thinking channel here; without it those
                // models write one themselves at the start of every reply. E2B and E4B do not.
                if self.chat_template.as_deref().is_some_and(|t| t.contains(r"'<|channel>thought\n<channel|>'")) {
                    out.push_str(GEMMA4_NO_THINKING);
                }
            }
            ChatTemplateFamily::Phi3 => {
                for (role, content) in messages {
                    let tag = if role.eq_ignore_ascii_case("system") {
                        "system"
                    } else if role.eq_ignore_ascii_case("assistant") {
                        "assistant"
                    } else {
                        "user"
                    };
                    out.push_str(&format!("<|{tag}|>\n{content}<|end|>\n"));
                }
                out.push_str("<|assistant|>\n");
            }
            ChatTemplateFamily::Phi4 => {
                for (role, content) in messages {
                    let tag = if role.eq_ignore_ascii_case("system") {
                        "system"
                    } else if role.eq_ignore_ascii_case("assistant") {
                        "assistant"
                    } else {
                        "user"
                    };
                    out.push_str(&format!("<|{tag}|>{content}<|end|>"));
                }
                out.push_str("<|assistant|>");
            }
            ChatTemplateFamily::MistralInst => {
                // Mistral 7B v0.3: `[INST] user [/INST]`. Tekken models (Nemo, Small 3, Ministral 3)
                // write the tags with no spaces; the newer ones have a `[SYSTEM_PROMPT]` block,
                // the others put the system text before the last user message.
                let tpl = self.chat_template.as_deref().unwrap_or("");
                let spaced = if tpl.is_empty() { self.spm.is_some() } else { tpl.contains("[INST] ") };
                let sys_block = tpl.contains("[SYSTEM_PROMPT]") || self.token_to_id.contains_key("[SYSTEM_PROMPT]");
                let is_sys = |r: &str| r.eq_ignore_ascii_case("system");
                // Reasoning models learn their `[THINK]` format from the template's default system
                // message; it is used when the chat has none.
                let default_sys = tpl.contains("[THINK]").then(|| jinja_default_system(tpl)).flatten();
                let system = messages
                    .iter()
                    .find(|(r, _)| is_sys(r))
                    .map(|(_, c)| c.as_str())
                    .or(default_sys.as_deref());
                let last_user = messages
                    .iter()
                    .rposition(|(r, _)| !is_sys(r) && !r.eq_ignore_ascii_case("assistant"));
                out.push_str("<s>");
                if let (true, Some(sys)) = (sys_block, system) {
                    out.push_str(&format!("[SYSTEM_PROMPT]{sys}[/SYSTEM_PROMPT]"));
                }
                for (i, (role, content)) in messages.iter().enumerate() {
                    if is_sys(role) {
                        continue;
                    } else if role.eq_ignore_ascii_case("assistant") {
                        let sep = if spaced { " " } else { "" };
                        out.push_str(&format!("{sep}{content}</s>"));
                    } else {
                        let sys = match system {
                            Some(sys) if !sys_block && Some(i) == last_user => format!("{sys}\n\n"),
                            _ => String::new(),
                        };
                        if spaced {
                            out.push_str(&format!("[INST] {sys}{content} [/INST]"));
                        } else {
                            out.push_str(&format!("[INST]{sys}{content}[/INST]"));
                        }
                    }
                }
            }
        }
        out
    }

    #[inline]
    pub fn is_stop_token(&self, id: u32) -> bool {
        self.stop_tokens.contains(&id)
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        if let Some(ref spm) = self.spm {
            return self.encode_spm(spm, text);
        }
        // One pass over the text: only a byte that starts some special token is looked at closer.
        // A search of the whole rest for every token made a long chat take time by its square.
        let mut starts = [false; 256];
        for (pat, _) in &self.special_tokens {
            if let Some(&b) = pat.as_bytes().first() {
                starts[b as usize] = true;
            }
        }
        let bytes = text.as_bytes();
        let special_at = |i: usize| {
            if !starts[bytes[i] as usize] {
                return None;
            }
            self.special_tokens.iter().find(|(pat, _)| !pat.is_empty() && bytes[i..].starts_with(pat.as_bytes()))
        };
        let mut out = Vec::new();
        let mut cursor = 0usize;
        while cursor < text.len() {
            if let Some((pat, id)) = special_at(cursor) {
                out.push(*id);
                cursor += pat.len();
                continue;
            }
            let next = (cursor + 1..text.len()).find(|&i| special_at(i).is_some()).unwrap_or(text.len());
            let segment = &text[cursor..next];
            let pieces = if matches!(self.pre, PreTokenizer::Gpt4o | PreTokenizer::Tekken) {
                split_pretokens_o200k(segment, self.pre == PreTokenizer::Gpt4o, self.pre.max_digits())
            } else {
                split_pretokens(segment, self.pre.max_digits(), self.pre == PreTokenizer::Qwen35)
            };
            for piece in pieces {
                self.encode_piece(piece, &mut out);
            }
            cursor = next;
        }
        out
    }

    /// Whether `text` begins with a control token, which `encode` never joins to what is before it.
    pub fn starts_with_control(&self, text: &str) -> bool {
        match self.spm {
            Some(ref spm) => text.chars().next().and_then(|c| spm.specials.get(&c)).is_some_and(|l| l.iter().any(|(p, _)| text.starts_with(p.as_str()))),
            None => self.special_tokens.iter().any(|(p, _)| !p.is_empty() && text.starts_with(p.as_str())),
        }
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        let mut mapped = String::with_capacity(piece.len() * 2);
        for &b in piece.as_bytes() {
            mapped.push(self.byte_to_char[b as usize]);
        }
        // Whole-piece lookup only where the reference tokenizer does it (Llama 3); for Qwen2
        // the merges are always applied, which can give a different split.
        if self.pre.ignore_merges() {
            if let Some(&id) = self.token_to_id.get(&mapped) {
                out.push(id);
                return;
            }
        }

        let mut parts: Vec<String> = mapped.chars().map(|c| c.to_string()).collect();
        while parts.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..parts.len() - 1 {
                if let Some(&rank) = self
                    .merge_ranks
                    .get(&(parts[i].clone(), parts[i + 1].clone()))
                {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let merged = format!("{}{}", parts[best_idx], parts[best_idx + 1]);
            parts[best_idx] = merged;
            parts.remove(best_idx + 1);
        }

        for p in parts {
            if let Some(&id) = self.token_to_id.get(&p) {
                out.push(id);
            } else {
                for ch in p.chars() {
                    let s = ch.to_string();
                    if let Some(&id) = self.token_to_id.get(&s) {
                        out.push(id);
                    }
                }
            }
        }
    }

    /// llama.cpp SPM tokenization: special tokens split the text, each piece gets `▁` for spaces
    /// (and a leading one with `add_space_prefix`), then pieces merge by best vocab score with
    /// byte fallback.
    fn encode_spm(&self, spm: &SpmVocab, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut prev_special = true;
        let mut seg_start = 0usize;
        let mut i = 0usize;
        while i < text.len() {
            let c = text[i..].chars().next().unwrap();
            let hit = spm.specials.get(&c).and_then(|list| {
                list.iter().find(|(pat, _)| text[i..].starts_with(pat.as_str()))
            });
            if let Some((pat, id)) = hit {
                if seg_start < i {
                    self.spm_piece(spm, &text[seg_start..i], prev_special, &mut out);
                }
                out.push(*id);
                prev_special = true;
                i += pat.len();
                seg_start = i;
            } else {
                i += c.len_utf8();
            }
        }
        if seg_start < text.len() {
            self.spm_piece(spm, &text[seg_start..], prev_special, &mut out);
        }
        out
    }

    fn spm_piece(&self, spm: &SpmVocab, raw: &str, prev_special: bool, out: &mut Vec<u32>) {
        let mut text = String::with_capacity(raw.len() + 3);
        if spm.add_space_prefix && prev_special {
            text.push('\u{2581}');
        }
        for c in raw.chars() {
            text.push(if c == ' ' { '\u{2581}' } else { c });
        }
        if spm.bpe {
            // Words are runs of newlines and runs of other text; a newline run that is a token
            // stays whole.
            let mut start = 0usize;
            let bytes = text.as_bytes();
            while start < bytes.len() {
                let nl = bytes[start] == b'\n';
                let mut end = start;
                while end < bytes.len() && (bytes[end] == b'\n') == nl {
                    end += 1;
                }
                let word = &text[start..end];
                match self.token_to_id.get(word) {
                    Some(&id) if nl => out.push(id),
                    _ => self.bpe_rank_word(spm, word, out),
                }
                start = end;
            }
            return;
        }
        // Symbols: one UTF-8 char each, as a doubly linked list of byte ranges.
        struct Sym {
            start: usize,
            len: usize,
            prev: isize,
            next: isize,
        }
        let mut syms: Vec<Sym> = Vec::new();
        for (k, (off, c)) in text.char_indices().enumerate() {
            syms.push(Sym { start: off, len: c.len_utf8(), prev: k as isize - 1, next: k as isize + 1 });
        }
        if syms.is_empty() {
            return;
        }
        let n = syms.len();
        syms[n - 1].next = -1;
        // Max-heap of (score, left, right, size); stale entries are skipped on pop.
        #[derive(PartialEq)]
        struct Bigram(f32, usize, usize, usize);
        impl Eq for Bigram {}
        impl PartialOrd for Bigram {
            fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(o))
            }
        }
        impl Ord for Bigram {
            fn cmp(&self, o: &Self) -> std::cmp::Ordering {
                // Higher score first; on a tie the leftmost pair first (llama.cpp comparator).
                self.0.partial_cmp(&o.0).unwrap_or(std::cmp::Ordering::Equal).then(o.1.cmp(&self.1))
            }
        }
        let mut heap = std::collections::BinaryHeap::new();
        let try_add = |l: isize, r: isize, syms: &Vec<Sym>, heap: &mut std::collections::BinaryHeap<Bigram>| {
            if l < 0 || r < 0 {
                return;
            }
            let (l, r) = (l as usize, r as usize);
            let start = syms[l].start;
            let size = syms[l].len + syms[r].len;
            let Some(&id) = self.token_to_id.get(&text[start..start + size]) else { return };
            let score = spm.scores.get(id as usize).copied().unwrap_or(0.0);
            heap.push(Bigram(score, l, r, size));
        };
        for k in 1..n {
            try_add(k as isize - 1, k as isize, &syms, &mut heap);
        }
        while let Some(Bigram(_, l, r, size)) = heap.pop() {
            if syms[l].len == 0 || syms[r].len == 0 || syms[l].len + syms[r].len != size {
                continue;
            }
            syms[l].len += syms[r].len;
            syms[r].len = 0;
            syms[l].next = syms[r].next;
            if syms[r].next >= 0 {
                let nx = syms[r].next as usize;
                syms[nx].prev = l as isize;
            }
            let (p, nx) = (syms[l].prev, syms[l].next);
            try_add(p, l as isize, &syms, &mut heap);
            try_add(l as isize, nx, &syms, &mut heap);
        }
        // Every merge forms a vocab piece, so a symbol is either a token or a single char that
        // is not in the vocabulary (byte fallback).
        let mut k: isize = 0;
        while k >= 0 {
            let sy = &syms[k as usize];
            let piece = &text[sy.start..sy.start + sy.len];
            if let Some(&id) = self.token_to_id.get(piece) {
                out.push(id);
            } else {
                for &byte in piece.as_bytes() {
                    if let Some(id) = spm.byte_tokens[byte as usize] {
                        out.push(id);
                    }
                }
            }
            k = sy.next;
        }
    }

    /// llama.cpp BPE merging of one word by merge rank (lowest first, leftmost on a tie), then
    /// `<0xXX>` byte fallback for pieces outside the vocabulary.
    fn bpe_rank_word(&self, spm: &SpmVocab, word: &str, out: &mut Vec<u32>) {
        struct Sym {
            start: usize,
            len: usize,
            prev: isize,
            next: isize,
        }
        let mut syms: Vec<Sym> = word
            .char_indices()
            .enumerate()
            .map(|(k, (off, c))| Sym { start: off, len: c.len_utf8(), prev: k as isize - 1, next: k as isize + 1 })
            .collect();
        if syms.is_empty() {
            return;
        }
        let n = syms.len();
        syms[n - 1].next = -1;
        // Min-heap on (rank, left); stale entries are skipped on pop.
        let mut heap = std::collections::BinaryHeap::new();
        let try_add = |l: isize, r: isize, syms: &Vec<Sym>, heap: &mut std::collections::BinaryHeap<std::cmp::Reverse<(usize, usize, usize, usize)>>| {
            if l < 0 || r < 0 {
                return;
            }
            let (l, r) = (l as usize, r as usize);
            let a = &word[syms[l].start..syms[l].start + syms[l].len];
            let b = &word[syms[r].start..syms[r].start + syms[r].len];
            if let Some(&rank) = self.merge_ranks.get(&(a.to_string(), b.to_string())) {
                heap.push(std::cmp::Reverse((rank, l, r, syms[l].len + syms[r].len)));
            }
        };
        for k in 1..n {
            try_add(k as isize - 1, k as isize, &syms, &mut heap);
        }
        while let Some(std::cmp::Reverse((_, l, r, size))) = heap.pop() {
            if syms[l].len == 0 || syms[r].len == 0 || syms[l].len + syms[r].len != size || syms[l].next != r as isize {
                continue;
            }
            syms[l].len += syms[r].len;
            syms[r].len = 0;
            syms[l].next = syms[r].next;
            if syms[r].next >= 0 {
                let nx = syms[r].next as usize;
                syms[nx].prev = l as isize;
            }
            let (p, nx) = (syms[l].prev, syms[l].next);
            try_add(p, l as isize, &syms, &mut heap);
            try_add(l as isize, nx, &syms, &mut heap);
        }
        let mut k: isize = 0;
        while k >= 0 {
            let sy = &syms[k as usize];
            let piece = &word[sy.start..sy.start + sy.len];
            if let Some(&id) = self.token_to_id.get(piece) {
                out.push(id);
            } else {
                for &byte in piece.as_bytes() {
                    if let Some(id) = spm.byte_tokens[byte as usize] {
                        out.push(id);
                    }
                }
            }
            k = sy.next;
        }
    }

    pub fn decode_bytes(&self, token_ids: &[u32]) -> Vec<u8> {
        if let Some(ref spm) = self.spm {
            let mut bytes = Vec::with_capacity(token_ids.len() * 4);
            for &id in token_ids {
                let Some(tok) = self.id_to_token.get(id as usize) else { continue };
                // Gemma 4 thinking channel reads as the `<think>` block of other reasoning models.
                if tok == "<|channel>" || tok == "<channel|>" {
                    bytes.extend_from_slice(if tok == "<|channel>" { b"<think>" } else { b"</think>" });
                    continue;
                }
                match spm.token_type.get(id as usize).copied().unwrap_or(1) {
                    SPM_TYPE_CONTROL => {}
                    SPM_TYPE_BYTE => {
                        if let Some(b) = tok.strip_prefix("<0x").and_then(|h| h.strip_suffix('>')) {
                            if let Ok(v) = u8::from_str_radix(b, 16) {
                                bytes.push(v);
                            }
                        }
                    }
                    SPM_TYPE_USER_DEFINED => bytes.extend_from_slice(tok.as_bytes()),
                    _ => bytes.extend_from_slice(tok.replace('\u{2581}', " ").as_bytes()),
                }
            }
            return bytes;
        }
        let mut bytes = Vec::with_capacity(token_ids.len() * 4);
        for &id in token_ids {
            if let Some(tok) = self.id_to_token.get(id as usize) {
                // Mistral reasoning tags read as the `<think>` block other reasoning models write.
                if tok == "[THINK]" || tok == "[/THINK]" {
                    bytes.extend_from_slice(if tok == "[THINK]" { b"<think>" } else { b"</think>" });
                } else if tok.starts_with("<|") && tok.ends_with("|>") {
                    bytes.extend_from_slice(tok.as_bytes());
                } else {
                    for ch in tok.chars() {
                        if let Some(&b) = self.char_to_byte.get(&ch) {
                            bytes.push(b);
                        } else {
                            let mut tmp = [0u8; 4];
                            bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                        }
                    }
                }
            }
        }
        bytes
    }

    pub fn decode(&self, token_ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(token_ids)).into_owned()
    }
}

/// Empty thinking channel of the larger Gemma 4 models: the reply starts at once.
pub(crate) const GEMMA4_NO_THINKING: &str = "<|channel>thought\n<channel|>";

/// Incremental token-by-token UTF-8 decoder (F1).
///
/// BPE tokenizers frequently split multi-byte UTF-8 characters (emoji, CJK, accented letters)
/// across multiple consecutive tokens. `Utf8Stream` buffers incomplete trailing UTF-8 byte
/// sequences until the following token(s) complete them instead of emitting `U+FFFD` (``).
#[derive(Default, Debug, Clone)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    /// Appends raw bytes decoded from one or more tokens and returns the valid UTF-8 prefix
    /// ready to emit immediately (may be empty while waiting for continuation bytes).
    pub fn push(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() && self.pending.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return out;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        if let Ok(prefix) = std::str::from_utf8(&self.pending[..valid]) {
                            out.push_str(prefix);
                        }
                    }
                    match e.error_len() {
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..valid + bad);
                        }
                        None => {
                            if valid > 0 {
                                self.pending.drain(..valid);
                            }
                            return out;
                        }
                    }
                }
            }
        }
    }

    /// Convenience helper: decodes `token_ids` to raw bytes and feeds them into the stream.
    #[inline]
    pub fn push_tokens(&mut self, tokenizer: &BpeTokenizer, token_ids: &[u32]) -> String {
        let bytes = tokenizer.decode_bytes(token_ids);
        self.push(&bytes)
    }

    /// Flushes any trailing incomplete bytes at the end of generation (replacing with `U+FFFD`).
    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[inline]
fn in_ranges(table: &[(u32, u32)], cp: u32) -> bool {
    table
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// `\p{L}`
#[inline]
fn is_letter(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphabetic()
    } else {
        in_ranges(LETTER_RANGES, c as u32)
    }
}

/// `\p{N}`
#[inline]
fn is_number(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_digit()
    } else {
        in_ranges(NUMBER_RANGES, c as u32)
    }
}

/// Splits text into pre-tokens with the Qwen2 / Llama 3 regex (see [`PreTokenizer`]),
/// `max_digits` = the `K` of `\p{N}{1,K}`. Port of llama.cpp's
/// `unicode_regex_split_custom_llama3`, which implements that regex without a regex engine.
/// `marks`: Qwen3.5, where `[\p{L}\p{M}]+` makes words and marks are not punctuation.
fn split_pretokens<'a>(s: &'a str, max_digits: usize, marks: bool) -> Vec<&'a str> {
    let cps: Vec<(usize, char)> = s.char_indices().collect();
    let n = cps.len();
    let byte = |i: usize| if i < n { cps[i].0 } else { s.len() };
    let at = |i: usize| if i < n { Some(cps[i].1) } else { None };
    let is_word = |c: char| is_letter(c) || (marks && is_mark(c));
    let letter = |i: usize| at(i).is_some_and(is_word);
    let number = |i: usize| at(i).is_some_and(is_number);
    let space = |i: usize| at(i).is_some_and(char::is_whitespace);
    let lower = |c: char| c.to_lowercase().next().unwrap_or(c);

    let mut out = Vec::new();
    let mut start = 0usize;
    let mut pos = 0usize;
    let add = |end: usize, start: &mut usize, out: &mut Vec<&'a str>| {
        if end > *start {
            out.push(&s[byte(*start)..byte(end)]);
        }
        *start = end;
    };

    while pos < n {
        let c = cps[pos].1;

        // (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
        if c == '\'' && pos + 1 < n {
            let c1 = lower(cps[pos + 1].1);
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                pos += 2;
                add(pos, &mut start, &mut out);
                continue;
            }
            if pos + 2 < n {
                let c2 = lower(cps[pos + 2].1);
                if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
                    pos += 3;
                    add(pos, &mut start, &mut out);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?\p{L}+
        if !(c == '\r' || c == '\n' || is_number(c)) && (is_word(c) || letter(pos + 1)) {
            pos += 1;
            while letter(pos) {
                pos += 1;
            }
            add(pos, &mut start, &mut out);
            continue;
        }

        // \p{N}{1,K}
        if is_number(c) {
            let mut ini = pos;
            while number(pos) {
                pos += 1;
                if pos - ini >= max_digits {
                    add(pos, &mut start, &mut out);
                    ini = pos;
                }
            }
            add(pos, &mut start, &mut out);
            continue;
        }

        // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
        let is_other = |i: usize| i < n && !space(i) && !letter(i) && !number(i);
        let p = if c == ' ' { pos + 1 } else { pos };
        if is_other(p) {
            pos = p;
            while is_other(pos) {
                pos += 1;
            }
            while matches!(at(pos), Some('\r') | Some('\n')) {
                pos += 1;
            }
            add(pos, &mut start, &mut out);
            continue;
        }

        let mut n_ws = 0usize;
        let mut last_end_r_or_n = 0usize;
        while space(pos + n_ws) {
            if matches!(at(pos + n_ws), Some('\r') | Some('\n')) {
                last_end_r_or_n = pos + n_ws + 1;
            }
            n_ws += 1;
        }
        // \s*[\r\n]+
        if last_end_r_or_n > 0 {
            pos = last_end_r_or_n;
            add(pos, &mut start, &mut out);
            continue;
        }
        // \s+(?!\S)
        if n_ws > 1 && pos + n_ws < n {
            pos += n_ws - 1;
            add(pos, &mut start, &mut out);
            continue;
        }
        // \s+
        if n_ws > 0 {
            pos += n_ws;
            add(pos, &mut start, &mut out);
            continue;
        }
        // no match: single code point
        pos += 1;
        add(pos, &mut start, &mut out);
    }
    out
}
fn is_mark(c: char) -> bool {
    let cp = c as u32;
    cp >= 0x300 && in_ranges(MARK_RANGES, cp)
}

/// GPT-4o and Tekken pre-tokenizers as llama.cpp runs them. Words:
/// `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+`
/// `|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*`, then (GPT-4o
/// only) `(?i:'s|'t|'re|'ve|'m|'ll|'d)?`; then `\p{N}{1,K}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
fn split_pretokens_o200k<'a>(s: &'a str, contractions: bool, max_digits: usize) -> Vec<&'a str> {
    let cps: Vec<(usize, char)> = s.char_indices().collect();
    let n = cps.len();
    let byte = |i: usize| if i < n { cps[i].0 } else { s.len() };
    let at = |i: usize| if i < n { Some(cps[i].1) } else { None };
    let letter = |i: usize| at(i).is_some_and(is_letter);
    let number = |i: usize| at(i).is_some_and(is_number);
    let space = |i: usize| at(i).is_some_and(char::is_whitespace);
    let lower = |i: usize| at(i).map(|c| c.to_lowercase().next().unwrap_or(c));
    // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] and [\p{Ll}\p{Lm}\p{Lo}\p{M}]
    let up = |i: usize| at(i).is_some_and(|c| is_mark(c) || (is_letter(c) && !in_ranges(LOWER_RANGES, c as u32)));
    let lo = |i: usize| at(i).is_some_and(|c| is_mark(c) || (is_letter(c) && !in_ranges(UPPER_RANGES, c as u32)));
    // up* lo+ (backtracking the up run until a lo char follows)
    let words_a = |p: usize| -> Option<usize> {
        let mut u = p;
        while up(u) {
            u += 1;
        }
        (p..=u).rev().find(|&k| lo(k)).map(|mut e| {
            while lo(e) {
                e += 1;
            }
            e
        })
    };
    // up+ lo*
    let words_b = |p: usize| -> Option<usize> {
        if !up(p) {
            return None;
        }
        let mut e = p;
        while up(e) {
            e += 1;
        }
        while lo(e) {
            e += 1;
        }
        Some(e)
    };

    let mut out = Vec::new();
    let mut start = 0usize;
    let mut pos = 0usize;
    let add = |end: usize, start: &mut usize, out: &mut Vec<&'a str>| {
        if end > *start {
            out.push(&s[byte(*start)..byte(end)]);
        }
        *start = end;
    };
    while pos < n {
        let c = cps[pos].1;
        // Words, in the regex's order: each alternative first with the optional prefix char.
        let prefix_ok = !(c == '\r' || c == '\n' || is_letter(c) || is_number(c));
        let word_end = (if prefix_ok { words_a(pos + 1) } else { None })
            .or_else(|| words_a(pos))
            .or_else(|| if prefix_ok { words_b(pos + 1) } else { None })
            .or_else(|| words_b(pos));
        if let Some(end) = word_end {
            pos = end;
            if contractions && at(pos) == Some('\'') {
                let (c1, c2) = (lower(pos + 1), lower(pos + 2));
                if matches!(c1, Some('s' | 't' | 'm' | 'd')) {
                    pos += 2;
                } else if matches!((c1, c2), (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l'))) {
                    pos += 3;
                }
            }
            add(pos, &mut start, &mut out);
            continue;
        }
        // \p{N}{1,K}
        if is_number(c) {
            let mut ini = pos;
            while number(pos) {
                pos += 1;
                if pos - ini >= max_digits {
                    add(pos, &mut start, &mut out);
                    ini = pos;
                }
            }
            add(pos, &mut start, &mut out);
            continue;
        }
        // ' ?[^\s\p{L}\p{N}]+[\r\n/]*'
        let is_other = |i: usize| i < n && !space(i) && !letter(i) && !number(i);
        let p = if c == ' ' { pos + 1 } else { pos };
        if is_other(p) {
            pos = p;
            while is_other(pos) {
                pos += 1;
            }
            while matches!(at(pos), Some('\r') | Some('\n') | Some('/')) {
                pos += 1;
            }
            add(pos, &mut start, &mut out);
            continue;
        }
        let mut n_ws = 0usize;
        let mut last_end_r_or_n = 0usize;
        while space(pos + n_ws) {
            if matches!(at(pos + n_ws), Some('\r') | Some('\n')) {
                last_end_r_or_n = pos + n_ws + 1;
            }
            n_ws += 1;
        }
        // \s*[\r\n]+
        if last_end_r_or_n > 0 {
            pos = last_end_r_or_n;
            add(pos, &mut start, &mut out);
            continue;
        }
        // \s+(?!\S)
        if n_ws > 1 && pos + n_ws < n {
            pos += n_ws - 1;
            add(pos, &mut start, &mut out);
            continue;
        }
        // \s+
        if n_ws > 0 {
            pos += n_ws;
            add(pos, &mut start, &mut out);
            continue;
        }
        pos += 1;
        add(pos, &mut start, &mut out);
    }
    out
}

/// The `default_system_message = '...'` literal of a chat template, unescaped.
fn jinja_default_system(tpl: &str) -> Option<String> {
    let start = tpl.find("default_system_message = '")? + "default_system_message = '".len();
    let mut out = String::new();
    let mut chars = tpl[start..].chars();
    while let Some(c) = chars.next() {
        match c {
            '\'' => return Some(out),
            '\\' => match chars.next()? {
                'n' => out.push('\n'),
                't' => out.push('\t'),
                other => out.push(other),
            },
            _ => out.push(c),
        }
    }
    None
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut extra = 0u32;

    for b in 0u16..=255 {
        let direct = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let ch = if direct {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b as u8);
    }
    (byte_to_char, char_to_byte)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// GPT-4o and Tekken splits, expected values from the tokenizer.json regexes (Python `regex`).
    #[test]
    fn o200k_pretokens() {
        let gpt4o: &[(&str, &[&str])] = &[
            ("Hello world", &["Hello", " world"]),
            ("HelloWorld don't I'LL", &["Hello", "World", " don't", " I'LL"]),
            ("12345678", &["123", "456", "78"]),
            ("a/b//c", &["a", "/b", "//", "c"]),
            ("!!\n/x", &["!!\n/", "x"]),
            ("  hi", &[" ", " hi"]),
            ("e\u{301}x y", &["e\u{301}x", " y"]),
            ("x\u{b2}", &["x", "\u{b2}"]),
            ("a\n\n b", &["a", "\n\n", " b"]),
            ("iPhone McDonald's ABCdef \u{4e2d}\u{6587} \u{1c5}x", &["i", "Phone", " Mc", "Donald's", " ABCdef", " \u{4e2d}\u{6587}", " \u{1c5}x"]),
            ("\u{dc}n\u{ef}code \u{c4}\u{d6}\u{dc}\u{e4}\u{f6}\u{fc} 2024-12-21", &["\u{dc}n\u{ef}code", " \u{c4}\u{d6}\u{dc}\u{e4}\u{f6}\u{fc}", " ", "202", "4", "-", "12", "-", "21"]),
            ("XMLHttpRequest getHTTPResponse", &["XMLHttp", "Request", " get", "HTTPResponse"]),
            (" \u{301}A\u{301}b", &[" \u{301}A\u{301}b"]),
        ];
        for (text, want) in gpt4o {
            assert_eq!(split_pretokens_o200k(text, true, 3), *want, "gpt-4o {text:?}");
        }
        let tekken: &[(&str, &[&str])] = &[
            ("Hello world", &["Hello", " world"]),
            ("HelloWorld don't I'LL", &["Hello", "World", " don", "'t", " I", "'LL"]),
            ("12345678", &["1", "2", "3", "4", "5", "6", "7", "8"]),
            ("a/b//c", &["a", "/b", "//", "c"]),
            ("!!\n/x", &["!!\n/", "x"]),
            ("  hi", &[" ", " hi"]),
            ("e\u{301}x y", &["e\u{301}x", " y"]),
            ("x\u{b2}", &["x", "\u{b2}"]),
            ("a\n\n b", &["a", "\n\n", " b"]),
            ("iPhone McDonald's ABCdef \u{4e2d}\u{6587} \u{1c5}x", &["i", "Phone", " Mc", "Donald", "'s", " ABCdef", " \u{4e2d}\u{6587}", " \u{1c5}x"]),
            ("\u{dc}n\u{ef}code \u{c4}\u{d6}\u{dc}\u{e4}\u{f6}\u{fc} 2024-12-21", &["\u{dc}n\u{ef}code", " \u{c4}\u{d6}\u{dc}\u{e4}\u{f6}\u{fc}", " ", "2", "0", "2", "4", "-", "1", "2", "-", "2", "1"]),
            ("XMLHttpRequest getHTTPResponse", &["XMLHttp", "Request", " get", "HTTPResponse"]),
            (" \u{301}A\u{301}b", &[" \u{301}A\u{301}b"]),
        ];
        for (text, want) in tekken {
            assert_eq!(split_pretokens_o200k(text, false, 1), *want, "tekken {text:?}");
        }
    }

    /// The Llama 3 splitter keeps the contraction apart and does not join marks to the word.
    #[test]
    fn llama3_pretokens_unchanged() {
        assert_eq!(split_pretokens("don't 12345", 3, false), vec!["don", "'t", " ", "123", "45"]);
        // Qwen3.5: combining marks stay in the word.
        assert_eq!(split_pretokens("नमस्ते world", 1, true), vec!["नमस्ते", " world"]);
        assert_ne!(split_pretokens("नमस्ते world", 1, false), vec!["नमस्ते", " world"]);
    }
}
