// Copyright 2026 ETH Zurich and University of Bologna.
//
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Author: Fatih Özdemir, ETH Zurich

#include "hp-dqmatmul-baseline.h"

#include "../../hp-fmatmul/kernel/hp-fmatmul.c"

#include <stdint.h>

#define CB_D 8u

void dq_dequantize_baseline(__fp16 *b, const __fp16 *b_cb0,
                            const __fp16 *b_cb1, const uint8_t *b_idx0,
                            const uint8_t *b_idx1,
                            const unsigned int k_start,
                            const unsigned int k_end,
                            const unsigned int N) {
  // The current benchmark format stores two additive FP16 codebooks with EI8
  // indices and does not carry per-row scaling factors.
  const unsigned int groups = N / CB_D;

  if ((k_start >= k_end) || (groups == 0))
    return;

  asm volatile("vsetvli zero, %0, e16, m1, ta, ma" ::"r"(CB_D));

  for (unsigned int k = k_start; k < k_end; ++k) {
    const uint8_t *idx0 = b_idx0 + k * groups;
    const uint8_t *idx1 = b_idx1 + k * groups;
    __fp16 *b_row = b + k * N;

    for (unsigned int g = 0; g < groups; ++g) {
      const __fp16 *cb0 = b_cb0 + ((unsigned int)idx0[g] * CB_D);
      const __fp16 *cb1 = b_cb1 + ((unsigned int)idx1[g] * CB_D);
      __fp16 *dst = b_row + g * CB_D;

      asm volatile("vle16.v  v0, (%[cb0])\n"
                   "vle16.v  v1, (%[cb1])\n"
                   "vfadd.vv v2, v0, v1\n"
                   "vse16.v  v2, (%[dst])\n"
                   :
                   : [cb0] "r"(cb0), [cb1] "r"(cb1), [dst] "r"(dst)
                   : "v0", "v1", "v2", "memory");
    }
  }
}

static inline void dq_matmul_baseline_scalar_tail(
    __fp16 *c, const __fp16 *a, const __fp16 *b, const unsigned int m_start,
    const unsigned int m_end, const unsigned int N, const unsigned int P,
    const unsigned int p_start, const unsigned int p_end) {
  for (unsigned int m = m_start; m < m_end; ++m) {
    for (unsigned int p = p_start; p < p_end; ++p) {
      float acc = 0.0f;
      for (unsigned int n = 0; n < N; ++n) {
        acc += (float)a[m * N + n] * (float)b[n * P + p];
      }
      c[m * P + p] = (__fp16)acc;
    }
  }
}

void dq_matmul_baseline(__fp16 *c, const __fp16 *a, const __fp16 *b,
                        const unsigned int m_start, const unsigned int m_end,
                        const unsigned int N, const unsigned int P,
                        const unsigned int p_start,
                        const unsigned int p_end) {
  unsigned int m = m_start;

  while ((m + 8) <= m_end) {
    matmul_8xVL(c, a, b, m, m + 8, N, P, p_start, p_end);
    m += 8;
  }

  while ((m + 4) <= m_end) {
    matmul_4xVL(c, a, b, m, m + 4, N, P, p_start, p_end);
    m += 4;
  }

  while ((m + 2) <= m_end) {
    matmul_2xVL(c, a, b, m, m + 2, N, P, p_start, p_end);
    m += 2;
  }

  if (m < m_end) {
    dq_matmul_baseline_scalar_tail(c, a, b, m, m_end, N, P, p_start, p_end);
  }
}
