// The Rust caller owns the observation scope on this thread. Decoder parser
// callbacks are synchronous. Metal command completion has its own retained owner.
#pragma once
#include <stdbool.h>
#include <stdint.h>

enum VorkGpuDomain { VORK_CUDA = 1, VORK_NVENC, VORK_METAL, VORK_VIDEOTOOLBOX, VORK_LIBAV };
extern void vork_gpu_report(enum VorkGpuDomain domain, int64_t code);
extern bool vork_gpu_stopped(void);

static inline int vork_gpu_result(enum VorkGpuDomain domain, int status) {
    if (status) vork_gpu_report(domain, status);
    return status;
}

// Never enter the driver again after a terminal result, including on cleanup.
#define GPU_CALL(domain, call) (vork_gpu_stopped() ? -1 : vork_gpu_result(domain, (call)))
