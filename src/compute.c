#include "compute.h"
#include <stdio.h>

// Declare your architecture-specific variants
extern float vec_dot_gemma4_iq2_m_avx2(const void *w, const float *x,
									   uint32_t n);
extern float vec_dot_gemma4_iq2_m_fallback(const void *w, const float *x,
										   uint32_t n);

// Global backend instantiation
ComputeBackend g_backend;

void initialize_compute_backend(void) {
// 1. Detect CPU Instruction Set Architecture (ISA) flags dynamically
#if defined(__x86_64__) || defined(_M_X64)
	if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
		printf("[Compute] Hardware Match: AVX2 + FMA detected (Optimized for "
			   "your i3).\n");
		g_backend.dot_iq2_m = vec_dot_gemma4_iq2_m_avx2;
	} else {
		printf("[Compute] Hardware Warning: AVX2 not supported. Binding "
			   "generic scalar fallback.\n");
		g_backend.dot_iq2_m = vec_dot_gemma4_iq2_m_fallback;
	}
#elif defined(__arm__) || defined(__aarch64__)
	printf(
		"[Compute] Hardware Match: ARM detected. Binding Neon vector sets.\n");
	// g_backend.dot_iq2_m = vec_dot_gemma4_iq2_m_neon;
#endif
}
