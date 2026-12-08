"""Verify equal rendered inputs and independent first pages without loading weights."""

import argparse
from array import array
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from tokenizers import Tokenizer
from transformers import AutoProcessor

from long_panel import PAGE, SHAPES, document
from probe_reasoning import retrieval_text


def main(args):
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    processor = AutoProcessor.from_pretrained(args.control, local_files_only=True)
    cases = []
    for target in (16384, 475000):
        docs = [document(tokenizer, target, seed, words) for seed, words in SHAPES]
        prompts = [retrieval_text(doc) if args.retrieval else doc.text for doc in docs]
        native = json.loads(subprocess.run(
            [args.renderer, args.checkpoint], input=json.dumps(prompts),
            text=True, stdout=subprocess.PIPE, check=True,
        ).stdout)
        prefixes, sizes = [], []
        for receipt, prompt in zip(native, prompts, strict=True):
            encoded = processor.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt", reasoning_effort="none",
            )["input_ids"][0]
            ids = array("I", encoded.tolist())
            if sys.byteorder != "little":
                ids.byteswap()
            if receipt != {"tokens": len(ids), "sha256": sha256(ids).hexdigest()}:
                raise ValueError(f"the renderers disagree for the {target}-token fixture")
            if abs(len(ids) - target) > PAGE:
                raise ValueError(f"rendered {target}-token fixture is out of range")
            prefixes.append(ids[:PAGE])
            sizes.append(len(ids))
        if prefixes[0] == prefixes[1]:
            raise ValueError("the two synthetic contexts share their first KV page")
        cases.append({"target": target, "inputs": sizes, "identical_tokens": True, "distinct_first_pages": True})
    with args.out.open("x") as stream:
        json.dump({"passed": True, "cases": cases}, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "control", "renderer", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--retrieval", action="store_true", help="Verify the retrieval-only prompts")
    main(parser.parse_args())
