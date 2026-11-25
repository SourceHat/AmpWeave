#!/usr/bin/env python3
"""Stage only reviewed native source from the pinned git objects."""

import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "vllm": ("vllm-project/vllm", "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"),
    "flashinfer": ("flashinfer-ai/flashinfer", "61f84d72101563f78f51598dc4d9d82c24197055"),
    "exllamav3": ("turboderp-org/exllamav3", "8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0"),
}


def git(checkout, *args):
    return subprocess.check_output(["git", "-C", str(checkout), *args])


def checkout(name, parent):
    repo, commit = PINS[name]
    path = parent / name
    path.mkdir(parents=True, exist_ok=True)
    if not (path / ".git").is_dir():
        git(path, "init", "-q")
    found = subprocess.run(
        ["git", "-C", str(path), "cat-file", "-e", commit + "^{commit}"],
        capture_output=True, check=False,
    )
    if found.returncode != 0:
        git(path, "fetch", "--depth=1", f"https://github.com/{repo}.git", commit)
    return path, commit


def stage(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "licenses").mkdir(exist_ok=True)

    def read(name, path):
        src, commit = trees[name]
        return git(src, "show", f"{commit}:{path}")

    def write(path, data):
        p = out / path
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, str):
            data = data.encode("utf-8")
        p.write_bytes(data)

    trees = {name: checkout(name, args.upstream) for name in PINS}
    for name in PINS:
        write(f"licenses/{name}.LICENSE", read(name, "LICENSE"))
        tree, commit = trees[name]
        if b"NOTICE" in git(tree, "ls-tree", "--name-only", commit).splitlines():
            write(f"licenses/{name}.NOTICE", read(name, "NOTICE"))

    marlin = "csrc/quantization/marlin/"
    for f in ["marlin.cuh", "marlin_dtypes.cuh", "kernel.h", "dequant.h", "marlin_mma.h", "marlin_template.h"]:
        write(f"marlin/{f}", read("vllm", marlin + f))
    scalar = read("vllm", "csrc/core/scalar_type.hpp").decode()
    scalar = scalar.replace(
        "#include <torch/headeronly/util/Exception.h>",
        '#include <stdexcept>\n#define STD_TORCH_CHECK(condition, ...) \\\n'
        '  do { if (!(condition)) throw std::runtime_error("invalid Marlin scalar type"); } while (false)',
    )
    write("marlin/core/scalar_type.hpp", scalar)
    repack = read("vllm", marlin + "awq_marlin_repack.cu").decode()
    begin = repack.index("namespace marlin {")
    end = repack.index("}  // namespace marlin", begin)
    write("marlin/repack.cuh",
          "// From vLLM awq_marlin_repack.cu (Apache-2.0); host Torch wrapper removed.\n"
          '#include "marlin.cuh"\n' + repack[begin:end] + "}  // namespace marlin\n")

    flashinfer = [
        "attention/cascade.cuh", "attention/default_prefill_params.cuh",
        "attention/mask.cuh", "attention/prefill.cuh", "attention/state.cuh",
        "attention/variant_helper.cuh", "attention/variants.cuh", "cp_async.cuh",
        "exception.h", "fastdiv.cuh", "frag_layout_swizzle.cuh", "layout.cuh",
        "math.cuh", "mma.cuh", "page.cuh", "permuted_smem.cuh", "pos_enc.cuh",
        "utils.cuh", "vec_dtypes.cuh",
    ]
    for f in flashinfer:
        p = f"include/flashinfer/{f}"
        write(p, read("flashinfer", p))

    exl = "exllamav3/exllamav3_ext/"
    for f in ["arch.cuh", "compat.cuh", "ptx.cuh", "ptx_portable.cuh",
              "quant/exl3_dq.cuh", "quant/codebook.cuh", "quant/hadamard_inner.cuh"]:
        write(f"exl3/{f}", read("exllamav3", exl + f))
    util = read("exllamav3", exl + "util.cuh").decode()
    util = (util[util.index("typedef struct __align__(8) half4"):util.index("half4;") + len("half4;")]
            + "\n" + util[util.index("union half2_uint32"):util.index("// Raise (with a Python stack trace")])
    reconstruct = read("exllamav3", exl + "quant/reconstruct.cu").decode()
    plain = reconstruct[reconstruct.index("template <int K, int cb"):reconstruct.index("// Batched variant")]
    had = reconstruct[reconstruct.index("// Fused reconstruct"):reconstruct.index("// Batched variant: blockIdx.z selects the matrix from per-matrix")]
    write("exl3/quant/reconstruct.cuh",
          "// From ExLlamaV3 reconstruct.cu/util.cuh (MIT); host Torch wrappers removed.\n"
          '#include <cuda_fp16.h>\n#include "../ptx.cuh"\n' + util + "\n"
          '#include "exl3_dq.cuh"\n#include "hadamard_inner.cuh"\n' + plain + had)
    write("revisions.txt", "".join(f"{name} {pin}\n" for name, (_, pin) in PINS.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=ROOT / ".work/upstream")
    parser.add_argument("--out", type=Path, default=ROOT / ".work/native-input")
    stage(parser.parse_args())
