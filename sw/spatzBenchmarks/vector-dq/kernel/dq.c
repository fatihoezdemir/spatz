// Copyright 2022 ETH Zurich and University of Bologna.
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

// Author: Matheus Cavalcante <matheusd@iis.ee.ethz.ch>

#include "dq.h"

#define RVV_V0 0u
#define RVV_V8 8u
#define RVX_T0 5u
// different encoding opcode than softhier
#define VLXBLK8EI8_V(vd, vs2, rs1, vm)                                                                            \
  (((uint32_t)2u << 29) | ((uint32_t)0u << 28) | ((uint32_t)1u << 26) |                                          \
   ((uint32_t)((vm) & 0x01u) << 25) | ((uint32_t)((vs2) & 0x1Fu) << 20) |                                         \
   ((uint32_t)((rs1) & 0x1Fu) << 15) | ((uint32_t)0u << 12) | ((uint32_t)((vd) & 0x1Fu) << 7) | (uint32_t)0x0Bu)

// void vector_dq_vptq_1x8_fast(const uint8_t *idx, const _Float16 *codebook,
//                              _Float16 *out, unsigned int groups) {
//   // 1. Set the configuration ONCE outside the loop.
//   // We use e16/m8 for the payload, which implicitly handles e8/m4 for indices.
//   unsigned int vl_payload;
//   asm volatile("vsetvli %0, %1, e16, m8, ta, ma" : "=r"(vl_payload) : "r"(groups * 8));

//   while (groups > 0) {
//     // Re-evaluate vl if we are at the end of the data
//     if (groups * 8 < vl_payload) {
//         asm volatile("vsetvli %0, %1, e16, m8, ta, ma" : "=r"(vl_payload) : "r"(groups * 8));
//     }

//     unsigned int groups_this_iter = vl_payload >> 3;

//     asm volatile(
//         // Load indices: v0 (e8/m4) is sufficient to index 32-64 blocks
//         "vle8.v  v0, (%0)\n" 
//         // Move codebook base to t0 for the custom VLXBLK
//         "mv      t0, %1\n"
//         // Custom Block Load
//         ".word   %2\n"
//         // Store results
//         "vse16.v v8, (%3)\n"
//         : 
//         : "r"(idx), "r"(codebook), 
//           "i"(VLXBLK8EI8_V(RVV_V8, RVV_V0, RVX_T0, 1)), 
//           "r"(out)
//         : "t0", "v0", "v8", "memory"
//     );

//     idx += groups_this_iter;
//     out += vl_payload; // vl_payload is groups * 8
//     groups -= groups_this_iter;
//   }
// }



void vector_dq_vptq_1x8(const uint8_t *idx, const _Float16 *codebook,
                        _Float16 *out, unsigned int groups) {
  if (groups == 0)
    return;
  unsigned int remaining_groups = groups;
  do {
    unsigned int groups_this_iter = remaining_groups < 32 ? remaining_groups : 32;
    unsigned int payload_elems = groups_this_iter * 8;

    // Indices: e8,m1 VLMAX=64 -> always fits groups_this_iter (<=32).
    asm volatile("vsetvli zero, %0, e8, m1, ta, ma\n"
                 "vle8.v    v0, (%1)\n"
                 :
                 : "r"(groups_this_iter), "r"(idx)
                 : "v0", "memory");

    // Payload: e16,m8 VLMAX=256 -> payload_elems <= 256.
    asm volatile("vsetvli zero, %2, e16, m8, ta, ma\n"
                 "mv        t0, %1\n"
                 ".word     %0\n"
                 "vse16.v   v8, (%3)\n"
                 :
                 : "i"(VLXBLK8EI8_V(RVV_V8, RVV_V0, RVX_T0, 1)),
                   "r"(codebook), "r"(payload_elems), "r"(out)
                 : "t0", "v8", "memory");

    idx += groups_this_iter;
    out += groups_this_iter * 8;
    remaining_groups -= groups_this_iter;
  } while (remaining_groups > 0);
}
