#!/usr/bin/env python3
"""Check Rust fixture rendering against a pinned comparator tokenizer."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("manifests", type=Path, nargs="+")
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    count = 0
    for manifest in args.manifests:
        with manifest.open() as f:
            header = json.loads(next(f))
            rows = header["primers"] + [json.loads(line) for line in f]
        for row in rows:
            prompt = row["prompt"]
            ids = tok.apply_chat_template(prompt["messages"], tools=prompt.get("tools"),
                                          enable_thinking=False, add_generation_prompt=True,
                                          tokenize=True)["input_ids"]
            actual = hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()
            if len(ids) != prompt["tokens"] or actual != prompt["ids_sha256"]:
                raise SystemExit(f"{manifest}: rendered token mismatch on {row['id']}")
            count += 1
    print(f"Transformers matched all {count} prompts across {len(args.manifests)} manifests")


if __name__ == "__main__":
    main()
