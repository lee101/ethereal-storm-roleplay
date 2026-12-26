#ifndef ESR_H
#define ESR_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define ESR_MAX_WIDTH 3072
#define ESR_VOCAB 1280
/* Twelve token IDs in chronological order. Returns -1 on bad arguments.
   out must have room for count floats. Pass 11 for chat/trade or 17 for dramatic reactions. */
int esr_logits(const void *weights, size_t bytes, const uint16_t tokens[12], float *out, int count);
/* Runtime presence only. Bit 0 CUDA, bit 1 ROCm. */
int esr_devices(void);
#ifdef __cplusplus
}
#endif
#endif
