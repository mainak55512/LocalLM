#ifndef COMPUTE_H
#define COMPUTE_H

#include <stdint.h>

// Unified function signature for any precision block dot-product
typedef float (*dot_product_t)(const void *__restrict weight_row,
							   const float *__restrict input_vec,
							   uint32_t num_elements);

// Engine computation router registry
typedef struct {
	dot_product_t dot_iq2_m;
	dot_product_t dot_q4_0;
	dot_product_t dot_q8_0;
	// Scalable to any future types (e.g., IQ1_S, FP4, etc.)
} ComputeBackend;

// Globally accessible backend instance resolved at boot
extern ComputeBackend g_backend;

void initialize_compute_backend(void);

#endif
