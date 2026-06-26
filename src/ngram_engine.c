#include <ngram_engine.h>

uint32_t predict_ngram_speculation(const uint32_t *token_history,
								   uint32_t current_len,
								   uint32_t *draft_buffer) {
	if (current_len < (N_GRAM_WINDOW * 2)) {
		return 0;
	}

	const uint32_t *search_key = &token_history[current_len - N_GRAM_WINDOW];
	for (int32_t i = (int32_t)(current_len - (N_GRAM_WINDOW * 2)); i >= 0;
		 i--) {
		if (memcmp(&token_history[i], search_key,
				   N_GRAM_WINDOW * sizeof(uint32_t)) == 0) {

			uint32_t available_tokens = current_len - (i + N_GRAM_WINDOW);
			uint32_t tokens_to_copy = (available_tokens < MAX_SPEC_LOOKAHEAD)
										  ? available_tokens
										  : MAX_SPEC_LOOKAHEAD;

			if (tokens_to_copy > 0) {
				memcpy(draft_buffer, &token_history[i + N_GRAM_WINDOW],
					   tokens_to_copy * sizeof(uint32_t));
				return tokens_to_copy;
			}
		}
	}
	return 0;
}
