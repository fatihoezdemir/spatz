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

#ifndef _DQ_H_
#define _DQ_H_

#include <stdint.h>


inline void vector_dq_vptq_1x8(const uint8_t *idx, const _Float16 *codebook,
                               _Float16 *out, unsigned int groups)
    __attribute__((always_inline));
void vector_dq_vptq_1x8_fast(const uint8_t *idx, const _Float16 *codebook,
                             _Float16 *out, unsigned int groups) __attribute__((always_inline));
#endif
