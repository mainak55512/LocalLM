#include <arena.h>
#include <bits/stdint-uintn.h>
#include <cstring.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define GGUF_MAGIC 0x46554747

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

char *skip_str(const uint8_t **ptr) {
	uint64_t len = get_gguf_elem_len(ptr);
	// *ptr += sizeof(uint64_t);

	Arena *str_arena = arena_init(1024);
	char *gguf_str = string(string_from_len(str_arena, len, (char *)*ptr));
	arena_free(&str_arena);
	*ptr += len;
	return gguf_str;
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

void read_tensor_header(const uint8_t **reader, uint64_t tensor_count) {
	// Arena *str_arena = arena_init(1024);
	for (uint64_t i = 0; i < tensor_count; i++) {
		// char *str = read_gguf_string(str_arena, &reader);
		skip_str(reader);
		uint32_t n_dims = get_gguf_elem_type(reader);

		for (size_t i = 0; i < n_dims; i++) {
			// uint64_t axis_size =
			get_gguf_elem_len(reader);
		}

		uint32_t ggml_type = get_gguf_elem_type(reader);
		uint64_t data_offset = get_gguf_elem_len(reader);

		printf(" -> Dims: %d, Type: %d, Offset: %ld \n", n_dims, ggml_type,
			   data_offset);
	}
	// arena_free(&str_arena);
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

	uint8_t *file_data =
		mmap(NULL, sb.st_size, PROT_READ, MAP_SHARED, file_handle, 0);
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

	read_tensor_header(&reader, header->tensor_count);

	close(file_handle);
	return 0;
}
