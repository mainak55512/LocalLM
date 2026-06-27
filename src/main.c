#include <LocalLM.h>
#include <kernels_gemma4.h>
uint32_t get_gguf_elem_type(const uint8_t **ptr) {
	uint32_t type_id = *(const uint32_t *)(*ptr);
	*ptr += sizeof(uint32_t);
	return type_id;
}

uint64_t get_gguf_elem_len(const uint8_t **ptr) {
	uint64_t len = *(const uint64_t *)(*ptr);
	*ptr += sizeof(uint64_t);
	return len;
}

void print_gguf_string(const uint8_t **ptr) {
	uint64_t len = get_gguf_elem_len(ptr);
	// *ptr += sizeof(uint64_t);

	printf("%.*s", (int)len, (const char *)*ptr);

	*ptr += len;
}

void skip_str(const uint8_t **ptr) {
	// uint64_t len = get_gguf_elem_len(ptr);
	// *ptr += sizeof(uint64_t);

	// Arena *str_arena = arena_init(1024);
	// char *gguf_str = string(string_from_len(str_arena, len, (char *)*ptr));
	// arena_free(&str_arena);
	// *ptr += len;
	// return gguf_str;
	*ptr += get_gguf_elem_len(ptr);
}

char *read_gguf_string(Arena *str_arena, const uint8_t **ptr) {
	uint64_t len = get_gguf_elem_len(ptr);
	// *ptr += sizeof(uint64_t);

	char *gguf_str = string(string_from_len(str_arena, len, (char *)*ptr));
	*ptr += len;
	return gguf_str;
}

GgufHeader *get_header_meta(uint8_t *file_data) {
	GgufHeader *header = (GgufHeader *)file_data;
	return header;
}

const uint8_t *get_reader(uint8_t *file_data) {
	const uint8_t *reader = file_data + sizeof(GgufHeader);
	return reader;
}

int print_header_meta(GgufHeader *header) {
	if (header->magic != GGUF_MAGIC) {
		return 1;
	}
	// printf("GGUF Version:      %u\n", header->version);
	// printf("Total Tensors:     %lu\n", header->tensor_count);
	// printf("Metadata KV Pairs: %lu\n", header->metadata_kv_count);
	return 0;
}

int read_header_kv(const uint8_t **reader, uint64_t meta_kv_count) {
	// printf("Top Metadata Keys discovered:\n");
	for (uint64_t i = 0; i < meta_kv_count /* && i < 5*/; i++) {
		// printf("  [%lu] Key: ", i);
		// print_gguf_string(&reader);
		skip_str(reader);
		// printf("\n");

		uint32_t type_id = get_gguf_elem_type(reader);
		// reader += sizeof(uint32_t);

		// printf("%.*s", (int)len, (const char *)*ptr);

		switch (type_id) {
		case GGUF_TYPE_UINT8:
		case GGUF_TYPE_INT8:
		case GGUF_TYPE_BOOL:
			*reader += 1;
			break;

		case GGUF_TYPE_UINT16:
		case GGUF_TYPE_INT16:
			*reader += 2;
			break;

		case GGUF_TYPE_UINT32:
		case GGUF_TYPE_INT32:
		case GGUF_TYPE_FLOAT32:
			*reader += 4;
			break;

		case GGUF_TYPE_UINT64:
		case GGUF_TYPE_INT64:
		case GGUF_TYPE_FLOAT64:
			*reader += 8;
			break;

		case GGUF_TYPE_STRING:
			skip_str(reader);
			break;

		case GGUF_TYPE_ARRAY: {
			uint32_t inner_type = get_gguf_elem_type(reader);

			uint64_t array_len = get_gguf_elem_len(reader);

			for (uint64_t j = 0; j < array_len; j++) {
				if (inner_type == GGUF_TYPE_STRING) {
					skip_str(reader);
				} else if (inner_type == GGUF_TYPE_UINT32 ||
						   inner_type == GGUF_TYPE_INT32 ||
						   inner_type == GGUF_TYPE_FLOAT32) {
					*reader += 4;
				} else if (inner_type == GGUF_TYPE_UINT64 ||
						   inner_type == GGUF_TYPE_INT64 ||
						   inner_type == GGUF_TYPE_FLOAT64) {
					*reader += 8;
				} else if (inner_type == GGUF_TYPE_UINT8 ||
						   inner_type == GGUF_TYPE_INT8 ||
						   inner_type == GGUF_TYPE_BOOL) {
					*reader += 1;
				}
			}
			break;
		}
		}
	}
	return 0;
}

void match_and_map_tensor(ModelContext *ctx, const char *name,
						  TensorMeta meta) {
	if (strstr(name, "token_embd.weight") ||
		strstr(name, "embed_tokens.weight")) {
		// embedding_layer = meta;
		ctx->embedding_layer = meta;
		// printf("[Index] Mapped Global Input Embedding\n");
		return;
	}
	if (strstr(name, "output.weight") || strstr(name, "lm_head.weight")) {
		// output_head_layer = meta;
		ctx->output_head_layer = meta;

		// printf("[Index] Mapped Global Output Head\n");
		return;
	}

	int layer_idx = -1;
	const char *blk_ptr = strstr(name, "blk.");
	if (blk_ptr) {
		sscanf(blk_ptr, "blk.%d.", &layer_idx);
	} else {
		const char *layers_ptr = strstr(name, "layers.");
		if (layers_ptr) {
			sscanf(layers_ptr, "layers.%d.", &layer_idx);
		}
	}

	if (layer_idx < 0 || layer_idx >= MAX_LAYERS)
		return;

	if ((uint32_t)layer_idx >= ctx->active_layer_count) {
		ctx->active_layer_count = (uint32_t)layer_idx + 1;
	}

	// blueprints[layer_idx].layer_index = layer_idx;

	CanonicalRole target_role = ROLE_CANONICAL_COUNT;

	if (strstr(name, "attn_q.weight") || strstr(name, "q_proj.weight")) {
		target_role = ROLE_ATTN_Q;
	} else if (strstr(name, "attn_k.weight") || strstr(name, "k_proj.weight")) {
		target_role = ROLE_ATTN_K;
	} else if (strstr(name, "attn_v.weight") || strstr(name, "v_proj.weight")) {
		target_role = ROLE_ATTN_V;
	} else if (strstr(name, "attn_qkv.weight") || strstr(name, "Wqkv.weight")) {
		target_role = ROLE_ATTN_QKV;
	} else if (strstr(name, "attn_output.weight") ||
			   strstr(name, "o_proj.weight")) {
		target_role = ROLE_ATTN_OUT;
	} else if (strstr(name, "ffn_gate.weight") ||
			   strstr(name, "gate_proj.weight")) {
		target_role = ROLE_FFN_GATE;
	} else if (strstr(name, "ffn_up.weight") ||
			   strstr(name, "up_proj.weight")) {
		target_role = ROLE_FFN_UP;
	} else if (strstr(name, "ffn_down.weight") ||
			   strstr(name, "down_proj.weight")) {
		target_role = ROLE_FFN_DOWN;
	} else if (strstr(name, "attn_norm.weight") ||
			   strstr(name, "input_layernorm.weight")) {
		target_role = ROLE_NORM_ATTN;
	} else if (strstr(name, "ffn_norm.weight") ||
			   strstr(name, "post_attention_layernorm.weight")) {
		target_role = ROLE_NORM_FFN;
	}

	if (target_role != ROLE_CANONICAL_COUNT) {
		ctx->blueprints[layer_idx].slots[target_role] = meta;
		ctx->blueprints[layer_idx].slot_active[target_role] = 1;
	}
}

uint64_t calculate_tensor_bytes(uint64_t total_elements, uint32_t ggml_type) {
	switch (ggml_type) {
	case 0:
		return total_elements * 4;
	case 1:
		return total_elements * 2;
	case 2:
		return (total_elements / 32) * 18;
	case 3:
		return (total_elements / 32) * 20;
	case 12:
		return (total_elements / 256) * 144;
	case 16:
		return (total_elements / 256) * 66;
	case 17:
		return (total_elements / 256) * 72;
	case 18:
		return (total_elements / 256) * 82;
	case 19:
		return (total_elements / 256) * 88;
	default:
		return total_elements;
	}
}

void read_tensor_header(const uint8_t **reader, uint64_t tensor_count,
						uint64_t tensor_data_base_offset, ModelContext *ctx) {
	Arena *str_arena = arena_init(4096);
	for (uint64_t i = 0; i < tensor_count; i++) {
		arena_reset(&str_arena);
		char *tensor_name = read_gguf_string(str_arena, reader);
		uint32_t n_dims = get_gguf_elem_type(reader);
		TensorMeta meta = {0};
		meta.ndims = n_dims;
		uint64_t total_elements = 1;

		for (size_t d = 0; d < n_dims; d++) {
			meta.shape[d] = get_gguf_elem_len(reader);
			if (d < 2) {
				total_elements *= meta.shape[d];
			}
		}

		// for (size_t i = 0; i < n_dims; i++) {
		// 	// uint64_t axis_size =
		// 	get_gguf_elem_len(reader);
		// }

		meta.ggml_type = get_gguf_elem_type(reader);
		uint64_t relative_offset = get_gguf_elem_len(reader);

		meta.file_offset = tensor_data_base_offset + relative_offset;

		meta.byte_size = calculate_tensor_bytes(total_elements, meta.ggml_type);

		match_and_map_tensor(ctx, tensor_name, meta);

		// printf(" -> Dims: %d, Type: %d, Offset: %ld \n", n_dims, ggml_type,
		// 	   data_offset);
	}
	arena_free(&str_arena);
}

void debug_print_model_context(ModelContext *ctx) {
	printf("\n================ MODEL CONTEXT DIAGNOSTIC REPORT "
		   "================\n");
	printf("Detected Active Layers: %u\n", ctx->active_layer_count);

	printf("\n[Global Layers]\n");
	printf("  Input Embedding: Offset = %lu, Size = %lu bytes\n",
		   ctx->embedding_layer.file_offset, ctx->embedding_layer.byte_size);
	printf("  Output Head:     Offset = %lu, Size = %lu bytes\n",
		   ctx->output_head_layer.file_offset,
		   ctx->output_head_layer.byte_size);

	printf("\n[Layer Blueprint Verification Matrix]\n");
	// printf("Layer | Q_Active | K_Active | V_Active | Gate_Active |
	// Down_Active "
	// 	   "| Estimated Layer Size\n");
	// printf("------|----------|----------|----------|-------------|-------------"
	// 	   "|---------------------\n");

	uint64_t overall_max_layer_size = 0;

	for (uint32_t i = 0; i < ctx->active_layer_count; i++) {
		LayerBlueprint *layer = &ctx->blueprints[i];

		uint64_t min_off = 0xFFFFFFFFFFFFFFFFULL;
		uint64_t max_off = 0;
		uint64_t max_off_tensor_size = 0;

		uint64_t layer_accumulated_bytes = 0;
		for (int r = 0; r < ROLE_CANONICAL_COUNT; r++) {
			if (layer->slot_active[r]) {
				layer_accumulated_bytes += layer->slots[r].byte_size;

				if (layer->slots[r].file_offset < min_off) {
					min_off = layer->slots[r].file_offset;
				}
				if (layer->slots[r].file_offset > max_off) {
					max_off = layer->slots[r].file_offset;
					max_off_tensor_size = layer->slots[r].byte_size;
				}
			}
		}

		layer->min_file_offset = min_off;
		layer->max_file_offset = max_off;

		layer->continuous_span_bytes =
			(max_off + max_off_tensor_size) - min_off;

		if (layer_accumulated_bytes > overall_max_layer_size) {
			overall_max_layer_size = layer_accumulated_bytes;
		}

		printf("  %02d  | Accumulated Tensor Size: %.2f MB | Physical File "
			   "Span: %.2f MB\n",
			   i, (double)layer_accumulated_bytes / (1024.0 * 1024.0),
			   (double)layer->continuous_span_bytes / (1024.0 * 1024.0));

		// printf("  %02d  |    %s     |    %s     |    %s     |      %s      |
		// " 	   "   %s      | %.2f MB\n", 	   i,
		// layer->slot_active[ROLE_ATTN_Q] ? "Y" : "N",
		// layer->slot_active[ROLE_ATTN_K] ? "Y" : "N",
		// 	   layer->slot_active[ROLE_ATTN_V] ? "Y" : "N",
		// 	   layer->slot_active[ROLE_FFN_GATE] ? "Y" : "N",
		// 	   layer->slot_active[ROLE_FFN_DOWN] ? "Y" : "N",
		// 	   (double)layer_accumulated_bytes / (1024.0 * 1024.0));
	}

	ctx->max_layer_byte_size = overall_max_layer_size;
	printf("-------------------------------------------------------------------"
		   "------------------\n");
	printf("CRITICAL ENGINE VALUE -> Max Layer Buffer Size required: %.2f MB\n",
		   (double)ctx->max_layer_byte_size / (1024.0 * 1024.0));
	printf("==================================================================="
		   "==================\n\n");
}

int main() {
	// int file_handle =
	// 	open("../models/SmolLM2-135M-Instruct-Q4_K_M.gguf", O_RDONLY);

	int file_handle =
		open("/home/mainak/models/gemma-4-E2B-it-UD-IQ2_M.gguf", O_RDONLY);

	if (file_handle == -1) {
		perror("Error opening file");
		return 1;
	}

	struct stat sb;

	if (fstat(file_handle, &sb) == -1) {
		perror("Error getting file size");
		close(file_handle);
		return 1;
	}

	// size_t header_map_size =
	// 	(sb.st_size < 16 * 1024 * 1024) ? sb.st_size : 16 * 1024 * 1024;

	size_t header_map_size = sb.st_size;
	uint8_t *file_data =
		mmap(NULL, header_map_size, PROT_READ, MAP_SHARED, file_handle, 0);
	if (file_data == MAP_FAILED) {
		perror("mmap failed");
		close(file_handle);
		return 1;
	}

	GgufHeader *header = get_header_meta(file_data);
	const uint8_t *reader = get_reader(file_data);

	int err = print_header_meta(header);
	if (err == 1) {
		printf("Error: Invalid GGUF magic standard.\n");
		munmap(file_data, sb.st_size);
		close(file_handle);
		return 1;
	}

	err = read_header_kv(&reader, header->metadata_kv_count);
	if (err == 1) {
		printf("Error: Unable to read header.\n");
		munmap(file_data, sb.st_size);
		close(file_handle);
		return 1;
	}

	uint64_t metadata_bytes_processed = (uint64_t)(reader - file_data);
	uint32_t alignment = 32;
	uint64_t tensor_data_base_offset =
		(metadata_bytes_processed + (alignment - 1)) & ~(alignment - 1);

	printf(
		"[Index] Metadata ends at %lu bytes. Aligned Data Base Offset: %lu\n",
		metadata_bytes_processed, tensor_data_base_offset);

	Arena *perm_arena = arena_init(1024 * 1024);
	ModelContext *ctx =
		(ModelContext *)arena_alloc(perm_arena, sizeof(ModelContext));

	EngineState *state =
		(EngineState *)arena_alloc(perm_arena, sizeof(EngineState));

	state->current_len = 0;
	read_tensor_header(&reader, header->tensor_count, tensor_data_base_offset,
					   ctx);

	printf("[Index] Complete! Universal blueprint generation verified.\n");

	debug_print_model_context(ctx);

	state->token_history[0] = 10;
	state->token_history[1] = 20;
	state->token_history[2] = 30; // Past match
	state->token_history[3] = 44;
	state->token_history[4] = 55;
	state->token_history[5] = 66; // Intermediate cargo
	state->token_history[6] = 10;
	state->token_history[7] = 20;
	state->token_history[8] = 30; // Active search key
	state->current_len = 9;

	while (state->current_len < MAX_CONTEXT) {
		uint32_t draft_buffer[MAX_SPEC_LOOKAHEAD] = {0};
		uint32_t draft_token_count = predict_ngram_speculation(
			state->token_history, state->current_len, draft_buffer);
		uint32_t accepted_token_count = 0;

		if (draft_token_count > 0) {
			// token history te speculated tokens append korbo
			// for (size_t i = 0; i < draft_token_count; i++) {
			// 	state->token_history[i + state->current_len] = draft_buffer[i];
			// }

			// TODO: ei puro token history verify korbe neural network,
			// accepted_token_count return korbe.

			// ekhonkar moto accepted_token_count e draft_token_count assign
			// korchi for testing
			accepted_token_count = draft_token_count;

			// accepted_token_count = verify_speculative_drafts_avx2();

		} else {
			printf("Kichu speculate korte pareni");

			// TODO: single token generation fallback

			break;
		}

		if (accepted_token_count == 0) {
			// Neural network ekta fresh token predict korbe, tai current len ke
			// +1 korbo
			state->current_len += 1;
		} else {
			printf(
				"[Engine] Verifier accepted %u tokens. Advancing timeline.\n",
				accepted_token_count);
			state->current_len += accepted_token_count;
		}
		break;
	}

	munmap(file_data, header_map_size);

	close(file_handle);
	arena_free(&perm_arena);
	return 0;
}
