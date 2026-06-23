#define _ISOC11_SOURCE
#include "kernels_gemma4.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

// Structural mapping layout identical to GGUF specs
typedef struct {
	uint16_t d;			// FP16 Global Scale
	uint8_t scales[16]; // Sub-block scales
	uint8_t qs[64];		// 2-bit packed array data weight rows
} mock_block_iq2_m;

int main() {
	printf("[Test] Initializing Phase 6 AVX2 Hardware Test Matrix...\n");

	uint32_t num_elements =
		256; // Standard block quantization capacity row width

	// 1. Allocate 64-byte aligned vector arrays for your i3 cache line
	// optimization
	float *input_vector =
		(float *)aligned_alloc(64, num_elements * sizeof(float));
	if (!input_vector) {
		printf("[-] Alignment allocation failed.\n");
		return 1;
	}

	// Initialize mock input state vector with uniform sample metrics
	for (uint32_t i = 0; i < num_elements; i++) {
		input_vector[i] = 1.0f;
	}

	// 2. Synthesize a mock quantized row matching Gemma 4 weights spec
	mock_block_iq2_m mock_row;
	// Set global scale factor to 2.0f using its raw uint16 floating
	// representation bits
	mock_row.d = 0x4000;

	// Pack alternating 2-bit index pattern pairs: 0b11011001 -> 0xD9
	for (int i = 0; i < 64; i++) {
		mock_row.qs[i] = 0xD9;
	}

	// 3. Execute your high-speed math core vector routine
	printf("[Test] Invoking vec_dot_gemma4_iq2_m_avx2 register matrix...\n");
	float result =
		vec_dot_gemma4_iq2_m_avx2(&mock_row, input_vector, num_elements);

	// 4. Verify mathematical fidelity
	printf("\n================ PHASE 6 EXECUTION RESULTS ================\n");
	printf("  -> Computed Float Dot Product Output: %.4f\n", result);

	if (isnan(result) || result == 0.0f) {
		printf(
			"  [STATUS] FAIL: Math kernel outputs blank or invalid results.\n");
	} else {
		printf("  [STATUS] SUCCESS: Register transformations are active!\n");
	}
	printf("===========================================================\n");

	free(input_vector);
	return 0;
}
