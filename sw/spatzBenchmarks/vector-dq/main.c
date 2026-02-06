// Copyright 2023 ETH Zurich and University of Bologna.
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

// Author: Matheus Cavalcante, ETH Zürich

#include <benchmark.h>
#include <debug.h>
#include <snrt.h>
#include <stdio.h>
#include <stdint.h>

#include DATAHEADER
#include "kernel/dq.c"

uint8_t *idx;
uint16_t *codebook;
uint16_t *out;

static inline int fp_check(const _Float16 a, const _Float16 b) {
  const float threshold = 0.0001f;

  // Absolute value
  float comp = (float)a - (float)b;
  if (comp < 0)
    comp = -comp;

  return comp > threshold;
}
static inline int uint16_check(const uint16_t a, const uint16_t b) {

  return a != b;
}
int main() {
  const unsigned int num_cores = snrt_cluster_core_num();
  const unsigned int cid = snrt_cluster_core_idx();

  // Reset timer
  unsigned int timer = (unsigned int)-1;

  const unsigned int groups = vq_groups;
  const unsigned int group_size = vq_group_size;
  const unsigned int out_elems = groups * group_size;
  const unsigned int groups_core = (cid == 0) ? groups : 0;

  // Allocate the matrices
  if (cid == 0) {
    idx = (uint8_t *)snrt_l1alloc(groups * sizeof(uint8_t));
    codebook = (_Float16 *)snrt_l1alloc(vq_codebook_entries * group_size * sizeof(_Float16));
    out = (_Float16 *)snrt_l1alloc(out_elems * sizeof(_Float16));
  }

  // Initialize the matrices
  if (cid == 0) {
    snrt_dma_start_1d(idx, vq_idx_dram, groups * sizeof(uint8_t));
    snrt_dma_start_1d(codebook, vq_codebook_dram,
                      vq_codebook_entries * group_size * sizeof(_Float16));
                      snrt_dma_wait_all();
                    }
  // Wait for all cores to finish

  snrt_cluster_hw_barrier();

  // Calculate internal pointers
  uint8_t *idx_int = idx;
  _Float16 *out_int = out;

  // Wait for all cores to finish
  snrt_cluster_hw_barrier();

  // Start dump
  if (cid == 0)
    start_kernel();

  // Start timer
  if (cid == 0)
    timer = benchmark_get_cycle();

  // Call kernel
  if (cid == 0)
    vector_dq_vptq_1x8(idx_int, codebook, out_int, groups_core);
    // vector_dq_vptq_1x8_fast(idx_int, codebook, out_int, groups_core);

  // Wait for all cores to finish
  snrt_cluster_hw_barrier();

  // End timer and check if new best runtime
  if (cid == 0)
    timer = benchmark_get_cycle() - timer;

  // End dump
  if (cid == 0)
    stop_kernel();

  // Check and display results
  if (cid == 0) {
    long unsigned int performance = 1000 * out_elems / timer;

    printf("\n----- (%d) vector-dq -----\n", groups);
    printf("The execution took %u cycles.\n", timer);
    printf("The throughput is %ld elem/1000cycle.\n", performance);

  }

  if (cid == 0) {
    for (unsigned int i = 0; i < out_elems; i++) {
      if (uint16_check(out[i], vq_ref_dram[i])) {
        // printf("Error: Index %d -> Result = %f, Expected = %f\n", i,
              //  (float)out[i], (float)vq_ref_dram[i]);
               uint16_t raw = ((uint16_t*)out)[i];
printf("out[%u]=0x%04x ref=0x%04x\n", i, raw, ((uint16_t*)vq_ref_dram)[i]);
      }
    }
  }

  // Wait for core 0 to finish displaying results
  snrt_cluster_hw_barrier();

  return 0;
}
