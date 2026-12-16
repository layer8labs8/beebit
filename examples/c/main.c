/*
 * Minimal C test program for BeeBit C API (`include/beebit.h` + `beebit.dll` / `libbeebit.so`).
 *
 * Build on Linux:
 *   cc examples/c/main.c -Iinclude -Ltarget/release-dll -lbeebit -Wl,-rpath,target/release-dll -o beebit_c_test
 * Build on Windows (MinGW):
 *   gcc examples/c/main.c -Iinclude -Ltarget/release-dll -lbeebit -o beebit_c_test.exe
 */
#include "beebit.h"
#include <stdio.h>
#include <stdlib.h>

static int on_token(const char *piece_utf8, size_t piece_len, void *user_data) {
    (void)user_data;
    fwrite(piece_utf8, 1, piece_len, stdout);
    fflush(stdout);
    return 0;
}

int main(int argc, char **argv) {
    const char *model = (argc > 1) ? argv[1] : "D:\\models\\Qwen3-0.6B-Q4_0.gguf";
    const char *prompt = (argc > 2) ? argv[2] : "The capital of France is";

    BeebitHandle *h = beebit_load(model, 6, 512, 0);
    if (!h) {
        fprintf(stderr, "beebit_load failed: %s\n", beebit_last_error());
        return 1;
    }

    int32_t n_tok = beebit_tokenize(h, prompt, NULL, 0);
    if (n_tok < 0) {
        fprintf(stderr, "beebit_tokenize failed: %s\n", beebit_last_error());
        beebit_free(h);
        return 1;
    }
    uint32_t *ids = (uint32_t *)malloc((size_t)n_tok * sizeof(uint32_t));
    if (ids) {
        beebit_tokenize(h, prompt, ids, n_tok);
        printf("Prompt tokens (%d):", n_tok);
        for (int32_t i = 0; i < n_tok; ++i) {
            printf(" %u", ids[i]);
        }
        printf("\n");
        free(ids);
    }

    printf("%s", prompt);
    fflush(stdout);
    int32_t gen = beebit_generate(h, prompt, 16, 0.0f, 0, 0, on_token, NULL);
    printf("\n[generated %d tokens]\n", gen);

    beebit_free(h);
    return (gen >= 0) ? 0 : 1;
}
