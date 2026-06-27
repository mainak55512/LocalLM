#ifndef LOCALLM_H
#include <arena.h>
#include <bits/stdint-uintn.h>
#include <cstring.h>
#include <fcntl.h>
#include <ngram_engine.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define GGUF_MAGIC 0x46554747
#define MAX_LAYERS 128

#define HARD_RAM_CAP_MB 500

#define MAX_CONTEXT 2048

// Declare the external AVX2 computation handles implemented in Phase 6
extern float vec_dot_gemma4_iq2_m_avx2(const void *__restrict weight_row_void,
									   const float *__restrict input_vec,
									   uint32_t num_elements);

typedef enum {
	ROLE_ATTN_Q,
	ROLE_ATTN_K,
	ROLE_ATTN_V,
	ROLE_ATTN_QKV,
	ROLE_ATTN_OUT,
	ROLE_FFN_GATE,
	ROLE_FFN_UP,
	ROLE_FFN_DOWN,
	ROLE_NORM_ATTN,
	ROLE_NORM_FFN,
	ROLE_CANONICAL_COUNT
} CanonicalRole;

typedef struct {
	uint64_t file_offset;
	uint64_t byte_size;
	uint32_t ggml_type;
	uint64_t shape[4];
	uint32_t ndims;
} TensorMeta;

typedef struct {
	uint32_t layer_index;
	TensorMeta slots[ROLE_CANONICAL_COUNT];
	int slot_active[ROLE_CANONICAL_COUNT];

	uint64_t min_file_offset;
	uint64_t max_file_offset;
	uint64_t continuous_span_bytes;
} LayerBlueprint;

typedef enum {
	GGUF_TYPE_UINT8 = 0,
	GGUF_TYPE_INT8 = 1,
	GGUF_TYPE_UINT16 = 2,
	GGUF_TYPE_INT16 = 3,
	GGUF_TYPE_UINT32 = 4,
	GGUF_TYPE_INT32 = 5,
	GGUF_TYPE_FLOAT32 = 6,
	GGUF_TYPE_BOOL = 7,
	GGUF_TYPE_STRING = 8,
	GGUF_TYPE_ARRAY = 9,
	GGUF_TYPE_UINT64 = 10,
	GGUF_TYPE_INT64 = 11,
	GGUF_TYPE_FLOAT64 = 12,
} GgufType;

typedef struct {
	uint32_t magic;
	uint32_t version;
	uint64_t tensor_count;
	uint64_t metadata_kv_count;
} __attribute__((packed)) GgufHeader;

typedef struct {
	LayerBlueprint blueprints[MAX_LAYERS];
	TensorMeta embedding_layer;
	TensorMeta output_head_layer;
	uint32_t active_layer_count;
	uint64_t max_layer_byte_size;

	// Hardware Engine Allocations
	// uint8_t *pinned_brain_pool; // Fixed 140MB pool for Layers 0-2
	// uint8_t
	// 	*dynamic_layer_slot; // Dynamically scaled memory space for 1 layer max
} ModelContext;

typedef struct {
	uint32_t token_history[MAX_CONTEXT];
	uint32_t current_len;
} EngineState;

#endif
