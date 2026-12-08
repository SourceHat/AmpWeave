#!/usr/bin/env python3
"""Verify prompt tokenization and spatial positions with the local processor."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image
from transformers import AutoProcessor, Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel


def compare(binary, root):
    processor_path = root / "processor"
    proc = AutoProcessor.from_pretrained(processor_path, local_files_only=True)
    config = Qwen3VLConfig.from_pretrained(root / "text_encoder", local_files_only=True)

    class Layout:
        get_vision_position_ids = Qwen3VLModel.get_vision_position_ids
        get_rope_index = Qwen3VLModel.get_rope_index

    layout = Layout()
    layout.config = config
    system = "Comprehend and analyze the provided prompt."
    sys_ids = proc.apply_chat_template(
        [{"role":"system", "content":[{"type":"text", "text":system}]}],
        tokenize=True, return_dict=False,
    )[0]
    fixture = [
        ("A white porcelain teacup beside pink blossoms, soft afternoon light", []),
        ("Blend these two designs into a single stained glass window", [(320, 256), (256, 320)]),
    ]
    native = json.loads(subprocess.check_output([binary, processor_path], timeout=60))
    result = []
    for observed, (prompt, images) in zip(native, fixture, strict=True):
        marker = " ".join(
            f"<image{i+1}><|vision_start|><|image_pad|><|vision_end|>" for i in range(len(images))
        )
        rendered = (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{marker}{prompt}<|im_end|>\n<|im_start|>assistant\n"
        )
        inp = proc(text=[rendered], images=[Image.new("RGB", s) for s in images] or None,
                   padding=True, padding_side="left", return_tensors="pt")
        ids = inp.input_ids
        mm = inp.get("mm_token_type_ids")
        if mm is None:
            mm = (ids == proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")).int()
        pos, _ = layout.get_rope_index(ids, mm, image_grid_thw=inp.get("image_grid_thw"),
                                      attention_mask=inp.attention_mask)

        def digest(value):
            data = value.contiguous().numpy().astype("<i4", copy=False)
            return hashlib.sha256(data.tobytes()).hexdigest()

        report = dict(tokens=ids.numel(), skipped=len(sys_ids), visual_tokens=int(mm.sum()),
                      tokens_exact=digest(ids) == observed["token_hash"],
                      positions_exact=digest(pos.permute(1, 2, 0)) == observed["position_hash"])
        report["passed"] = (report["tokens_exact"] and report["positions_exact"]
                            and report["skipped"] == observed["skipped"]
                            and report["visual_tokens"] == observed["visual_tokens"])
        result.append(report)
    return dict(passed=all(r["passed"] for r in result), cases=result)


if __name__ == "__main__":
    binary, model, report = map(Path, sys.argv[1:4])
    result = compare(binary, model)
    with report.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    raise SystemExit(not result["passed"])
