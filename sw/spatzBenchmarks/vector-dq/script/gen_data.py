#!/usr/bin/env python3
# Copyright 2022 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

import argparse
import pathlib
import hjson
import numpy as np

np.random.seed(42)


def array_to_cstr(a, fmt=float, max_per_line=16):
    out = "{"
    count = 0
    # Flatten the array regardless of input shape
    if isinstance(a, np.ndarray):
        a = a.flat

    for el in a:
        if fmt == "int":
            out += "{}, ".format(int(el))
        else:
            # float or other numeric types
            out += "{}, ".format(el)

        count += 1
        if count % max_per_line == 0:
            out += "\n    "

    out = out.rstrip(", \n") + "}"
    return out


def emit_vq_layer(groups, entries, group_size, indices, codebook, result, dtype_str):
    # Map the internal type to the C type
    c_type = "_Float16" if dtype_str == "float16" else "uint16_t"
    layer_str = ""
    layer_str += '#include "layer.h"\n'
    layer_str += "#include <stdint.h>\n\n"
    layer_str += f"const unsigned int vq_groups = {groups};\n"
    layer_str += f"const unsigned int vq_codebook_entries = {entries};\n"
    layer_str += f"const unsigned int vq_group_size = {group_size};\n\n"

    layer_str += (
        f'static uint8_t vq_idx_dram[{groups}] __attribute__((section(".data"))) = '
        + array_to_cstr(indices, fmt="int")
        + ";\n\n\n"
    )
    layer_str += (
        f'static {c_type} vq_codebook_dram[{entries * group_size}] __attribute__((section(".data"))) = '
        + array_to_cstr(codebook, fmt="int" if dtype_str == "uint16" else float)
        + ";\n\n\n"
    )
    layer_str += (
        f"static const {c_type} vq_ref_dram[{groups * group_size}] = "
        + array_to_cstr(result, fmt="int" if dtype_str == "uint16" else float)
        + ";\n\n\n"
    )

    return layer_str


def main():
    parser = argparse.ArgumentParser(description="Generate data for vector DQ kernel")
    parser.add_argument(
        "-c", "--cfg", type=pathlib.Path, required=True, help="Select param config file"
    )
    parser.add_argument(
        "-t", "--dtype", type=str, choices=["float16", "uint16"], default="float16",
        help="Data type for codebook and reference (default: float16)"
    )
    # Add option to override vector_len from command line
    parser.add_argument(
        "-v", "--vector-len", type=int, default=None,
        help="Vector length / block size (overrides config file if provided) Currently allowed values: 4 , 8, 16 "
    )
    args = parser.parse_args()

    with args.cfg.open() as f:
        param = hjson.loads(f.read())

    if param.get("kernel") != "VQ":
        raise RuntimeError("Only kernel=VQ is supported in this script.")

    groups = int(param["centroids"])
    entries = 256
    # Use command-line vector_len if provided, otherwise use config file
    if args.vector_len is not None:
        group_size = args.vector_len
    else:
        group_size = int(param["vector_len"])

    # Set numpy dtype based on argument
    np_dtype = np.float16 if args.dtype == "float16" else np.uint16

    indices = np.arange(groups, dtype=np.uint8) % entries
    codebook = np.zeros((entries, group_size), dtype=np_dtype)

    for i in range(entries):
        # Even for uint16, we just assign the integer index value
        codebook[i, :] = np_dtype(i)

    result = codebook[indices].reshape(-1)

    file_path = pathlib.Path(__file__).parent.parent / "data"
    # Use two-parameter naming for CMakeLists.txt: data_${groups}_${group_size}.h
    file = file_path / (f"data_{groups}_{group_size}.h")

    emit_str = (
        "// Copyright 2023 ETH Zurich and University of Bologna.\n"
        + "// Licensed under the Apache License, Version 2.0, see LICENSE for details.\n"
        + "// SPDX-License-Identifier: Apache-2.0\n\n"
        + "// This file was generated automatically.\n\n"
    )
    emit_str += emit_vq_layer(groups, entries, group_size, indices, codebook, result, args.dtype)

    with file.open("w") as f:
        f.write(emit_str)

    # Print summary of what was generated
    print(f"Generated {file}")
    print(f"  Groups: {groups}, Block size: {group_size}, Entries: {entries}")


if __name__ == "__main__":
    main()
