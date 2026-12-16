#ifndef BEEBIT_H
#define BEEBIT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BEEBIT_ABI_VERSION 1u

typedef struct BeebitHandle BeebitHandle;

/**
 * Returns a static NUL-terminated UTF-8 library version string (e.g. "0.9.0").
 */
const char *beebit_version(void);

/**
 * Returns the C ABI compatibility version (matches BEEBIT_ABI_VERSION).
 */
uint32_t beebit_abi_version(void);

/**
 * Token streaming callback invoked for each complete UTF-8 piece (multi-byte characters split
 * across BPE tokens are buffered automatically so callbacks never receive split UTF-8 bytes).
 * piece_utf8 is NOT guaranteed to be NUL-terminated; use piece_len.
 * Return 0 to continue generation, or non-zero to stop early.
 */
typedef int (*beebit_token_cb)(const char *piece_utf8, size_t piece_len, void *user_data);

/**
 * Loads a GGUF model from disk.
 *
 * Thread safety: a BeebitHandle instance is NOT thread-safe and must not be used concurrently
 * from multiple threads without external synchronization.
 *
 * @param model_path UTF-8 NUL-terminated path to a .gguf file.
 * @param threads    Worker thread count (<= 0 uses default).
 * @param ctx_len    Maximum context length in tokens (<= 0 defaults to 2048).
 * @param gpu_layers -1 = auto, 0 = CPU only, >= 9999 = all GPU layers, > 0 = exact count.
 * @return Opaque handle, or NULL on error (call beebit_last_error()).
 */
BeebitHandle *beebit_load(
    const char *model_path,
    int32_t threads,
    int32_t ctx_len,
    int32_t gpu_layers
);

/**
 * Generates up to max_tokens from prompt_utf8, invoking cb for each complete UTF-8 piece.
 *
 * Session semantics: each call starts a fresh conversation from KV-cache position 0 (previous
 * calls are not retained in KV state). Pass full conversation history in prompt_utf8 if needed.
 * Thread safety: do not call concurrently on the same handle from multiple threads.
 *
 * @param handle              Model handle returned by beebit_load.
 * @param prompt_utf8         UTF-8 NUL-terminated prompt string.
 * @param max_tokens          Maximum number of tokens to generate.
 * @param temperature         <= 0.0 for greedy decoding; > 0.0 for stochastic sampling.
 * @param seed                0 for time-based seed; non-zero for deterministic sampling.
 * @param apply_chat_template Non-zero to wrap prompt_utf8 with the model's chat template.
 * @param cb                  Optional callback (may be NULL).
 * @param user_data           Opaque pointer forwarded to cb.
 * @return Number of tokens generated (>= 0), or -1 on error (call beebit_last_error()).
 */
int32_t beebit_generate(
    BeebitHandle *handle,
    const char *prompt_utf8,
    int32_t max_tokens,
    float temperature,
    uint64_t seed,
    int32_t apply_chat_template,
    beebit_token_cb cb,
    void *user_data
);

/**
 * Tokenizes UTF-8 text into out_tokens[0..out_cap].
 * Pass out_tokens == NULL or out_cap == 0 to query the required token count.
 *
 * @return Total token count (>= 0), or -1 on error (call beebit_last_error()).
 */
int32_t beebit_tokenize(
    const BeebitHandle *handle,
    const char *text_utf8,
    uint32_t *out_tokens,
    int32_t out_cap
);

/**
 * Releases a handle returned by beebit_load. Passing NULL is safe.
 */
void beebit_free(BeebitHandle *handle);

/**
 * Returns a thread-local NUL-terminated UTF-8 string describing the last error (or "").
 */
const char *beebit_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* BEEBIT_H */
