#include <LocalLM.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>

#define QK_K 256

typedef struct {
	uint16_t d;				   // Global block FP16 scale factor
	uint8_t scales[QK_K / 16]; // 16 bytes of sub-block scales
	uint8_t qs[QK_K / 4];	   // 64 bytes of packed 2-bit grid indices
} block_iq2_m;

// Force the compiler to recognize F16C target layout for this specific inline
// block
__attribute__((always_inline, target("f16c"))) inline static float
gemma4_fp16_to_fp32(uint16_t h) {
	__m128i v = _mm_cvtsi32_si128(h);
	__m128 f = _mm_cvtph_ps(v);
	return _mm_cvtss_f32(f);
}

/**
 * HIGH-SPEED GEMMA 4 EXCLUSIVE IQ2_M DOT PRODUCT KERNEL
 */
float vec_dot_gemma4_iq2_m_avx2(const void *__restrict weight_row_void,
								const float *__restrict input_vec,
								uint32_t num_elements) {
	const block_iq2_m *weight_row = (const block_iq2_m *)weight_row_void;
	uint32_t num_blocks = num_elements / QK_K;

	__m256 acc_global = _mm256_setzero_ps();
	__m256i mask_2bit = _mm256_set1_epi8(0x03);

	for (uint32_t b = 0; b < num_blocks; b++) {
		float block_scale = gemma4_fp16_to_fp32(weight_row[b].d);
		__m256 v_block_scale = _mm256_set1_ps(block_scale);

		const float *x_ptr = &input_vec[b * QK_K];

		for (uint32_t step = 0; step < 4; step++) {
			__m128i packed_128 =
				_mm_loadu_si128((const __m128i *)&weight_row[b].qs[step * 16]);
			__m256i packed_256 =
				_mm256_setr_m128i(packed_128, _mm_setzero_si128());

			// Unpack all 4 pairs of 2-bit values per byte
			__m256i raw_w0 = _mm256_and_si256(packed_256, mask_2bit);
			__m256i raw_w1 =
				_mm256_and_si256(_mm256_srli_epi32(packed_256, 2), mask_2bit);
			__m256i raw_w2 =
				_mm256_and_si256(_mm256_srli_epi32(packed_256, 4), mask_2bit);
			__m256i raw_w3 =
				_mm256_and_si256(_mm256_srli_epi32(packed_256, 6), mask_2bit);

			// Convert and center all 4 streams to standard 32-bit floats
			__m256 w0_f32 =
				_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
								  _mm256_extracti128_si256(raw_w0, 0))),
							  _mm256_set1_ps(1.5f));
			__m256 w1_f32 =
				_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
								  _mm256_extracti128_si256(raw_w1, 0))),
							  _mm256_set1_ps(1.5f));
			__m256 w2_f32 =
				_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
								  _mm256_extracti128_si256(raw_w2, 0))),
							  _mm256_set1_ps(1.5f));
			__m256 w3_f32 =
				_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
								  _mm256_extracti128_si256(raw_w3, 0))),
							  _mm256_set1_ps(1.5f));

			// Load the corresponding sections from your unquantized hidden
			// input vector arrays
			__m256 x0 = _mm256_loadu_ps(x_ptr + (step * 64) + 0);
			__m256 x1 = _mm256_loadu_ps(x_ptr + (step * 64) + 8);
			__m256 x2 = _mm256_loadu_ps(x_ptr + (step * 64) + 16);
			__m256 x3 = _mm256_loadu_ps(x_ptr + (step * 64) + 24);

			// Accumulate everything via Fused Multiply-Add
			acc_global = _mm256_fmadd_ps(_mm256_mul_ps(w0_f32, v_block_scale),
										 x0, acc_global);
			acc_global = _mm256_fmadd_ps(_mm256_mul_ps(w1_f32, v_block_scale),
										 x1, acc_global);
			acc_global = _mm256_fmadd_ps(_mm256_mul_ps(w2_f32, v_block_scale),
										 x2, acc_global);
			acc_global = _mm256_fmadd_ps(_mm256_mul_ps(w3_f32, v_block_scale),
										 x3, acc_global);
		}
	}

	float final_buffer[8];
	_mm256_storeu_ps(final_buffer, acc_global);

	return final_buffer[0] + final_buffer[1] + final_buffer[2] +
		   final_buffer[3] + final_buffer[4] + final_buffer[5] +
		   final_buffer[6] + final_buffer[7];
}

uint32_t verify_speculative_drafts_avx2(const uint8_t *file_data,
										EngineState *state,
										uint32_t drafted_count) {
	// state->token_history;
}
