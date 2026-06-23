#ifndef KERNELS_GEMMA4_H
#define KERNELS_GEMMA4_H

#include <stdint.h>

/**
 * HIGH-SPEED GEMMA 4 EXCLUSIVE IQ2_M DOT PRODUCT KERNEL
 * Computes the dot product between the input vector cache line (hidden state)
 * and an incoming, memory-mapped IQ2_M weight tensor layer row.
 */
float vec_dot_gemma4_iq2_m_avx2(const void *__restrict weight_row_void,
								const float *__restrict input_vec,
								uint32_t num_elements);

#endif // KERNELS_GEMMA4_H
