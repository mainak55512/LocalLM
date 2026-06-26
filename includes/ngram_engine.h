#ifndef N_GRAM_ENGINE_H
#include <memory.h>
#include <stdint.h>

#define N_GRAM_WINDOW 3
#define MAX_SPEC_LOOKAHEAD 4

uint32_t predict_ngram_speculation(const uint32_t *token_history,
								   uint32_t current_len,
								   uint32_t *draft_buffer);
#endif
