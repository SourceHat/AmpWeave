#!/usr/bin/env python3
"""Compare Qwen3-VL text trunks while holding actual vision embeddings fixed."""
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl import modeling_qwen3_vl as qwen


def fixture(width, height, shift):
    y, x = np.indices((height, width))
    pixels = np.stack(
        (3*x+y+shift, x+5*y+2*shift, 2*x+y+3*shift,
         np.where((x//19+y//23) % 2 == 0, 255, 167)), axis=-1,
    )
    rgba = Image.fromarray(pixels.astype(np.uint8))
    rgb = Image.new("RGB", (width, height), "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    return rgb


def words(values):
    return values.cpu().contiguous().view(torch.uint16).flatten().tolist()


def decode(values, shape):
    return torch.tensor(values, dtype=torch.uint16).view(torch.bfloat16).view(shape)


def metrics(got, want):
    got, want = got.double(), want.double()
    err = (got - want).square().sum(-1)
    power = want.square().sum(-1)
    return dict(relative_rms=(err.sum() / power.sum().clamp_min(1e-30)).sqrt().item(),
                worst_row_relative_rms=(err / power.clamp_min(1e-30)).sqrt().max().item(),
                exact=int((got == want).sum()), values=got.numel())


def compare(binary, root):
    model = root / "text_encoder"
    processor = AutoProcessor.from_pretrained(root / "processor", local_files_only=True)
    network = Qwen3VLForConditionalGeneration.from_pretrained(
        model, dtype=torch.bfloat16, local_files_only=True, device_map={"": "cuda"},
        attn_implementation="sdpa",
    ).eval().model
    system = "Comprehend and analyze the provided prompt."
    prompt = (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n"
              "<image1><|vision_start|><|image_pad|><|vision_end|> "
              "<image2><|vision_start|><|image_pad|><|vision_end|>"
              "Blend these two designs into a single stained glass window"
              "<|im_end|>\n<|im_start|>assistant\n")
    inp = processor(
        text=[prompt], images=[fixture(320, 256, 19), fixture(256, 320, 41)],
        padding=True, padding_side="left", return_tensors="pt",
    ).to("cuda")
    ids = inp.input_ids
    visual_mask = ids == network.config.image_token_id
    image_rows = torch.where(visual_mask[0])[0].tolist()
    rows = ids.shape[-1]
    samples = sorted({0, 13, 14, image_rows[0], image_rows[len(image_rows)//2],
                      image_rows[-1], rows - 2, rows - 1})
    positions, _ = network.get_rope_index(
        ids, inp.mm_token_type_ids, image_grid_thw=inp.image_grid_thw,
        attention_mask=inp.attention_mask,
    )
    visual = network.get_image_features(inp.pixel_values, inp.image_grid_thw)
    initial = torch.cat(visual.pooler_output)
    text = network.language_model
    embedded = text.embed_tokens(ids)
    embedded[visual_mask] = initial
    trace = {}
    heads = {}
    hooks = []

    def sample(name, x):
        trace[name] = x.reshape(rows, -1)[samples].cpu()

    def capture_rotary(*args, **kwargs):
        q, k = rotary(*args, **kwargs)
        if "query" not in heads:
            heads["query"], heads["key"] = (x.transpose(1, 2).reshape(rows, -1).cpu() for x in (q, k))
        return q, k

    rotary = qwen.apply_rotary_pos_emb
    first = text.layers[0]
    hooks.append(first.input_layernorm.register_forward_hook(lambda _, args, out: sample("0:norm", out)))
    hooks.append(first.self_attn.v_proj.register_forward_hook(
        lambda _, args, out: heads.update(value=out.reshape(rows, -1).cpu())))
    hooks.append(first.self_attn.o_proj.register_forward_pre_hook(
        lambda _, args: sample("0:attention", args[0])))
    for layer, block in enumerate(text.layers):
        hooks.append(block.register_forward_hook(
            lambda _, args, out, n=layer: sample(f"{n}:layer", out)))
    def trunk():
        with patch.object(text.norm, "forward", lambda x: x):
            return text(inputs_embeds=embedded, attention_mask=inp.attention_mask,
                        position_ids=positions, use_cache=False, visual_pos_masks=visual_mask,
                        deepstack_visual_embeds=visual.deepstack_features).last_hidden_state[0].cpu()

    sample("0:input", embedded)
    try:
        with patch.object(qwen, "apply_rotary_pos_emb", capture_rotary):
            expected = trunk()
    finally:
        for hook in hooks:
            hook.remove()
    with sdpa_kernel(SDPBackend.MATH):
        math = trunk()

    fixture_data = dict(
        tokens=ids[0].tolist(), positions=positions[:, 0, :].T.tolist(),
        visual_rows=image_rows, trace_rows=samples,
        features=[words(x) for x in (initial, *visual.deepstack_features)],
    )
    run = subprocess.run(
        [binary, model, "--feature-fixture"], input=json.dumps(fixture_data).encode(),
        capture_output=True, timeout=300,
    )
    if run.returncode:
        return dict(passed=False, native_exit=run.returncode,
                    sites=[s for s in ("Qwen3-VL", "RMSNorm", "cuBLAS", "CUDA")
                           if s.encode() in run.stderr])
    actual = json.loads(run.stdout)
    for op, tensor in heads.items():
        trace[f"0:{op}"] = tensor[samples]
    stages = {
        name: metrics(decode(values, trace[name].shape), trace[name])
        for name, values in actual["trace"].items()
    }
    native = decode(actual["words"], expected.shape)
    native_error = metrics(native, expected)
    return dict(
        passed=(actual["repeat_exact"] and native_error["relative_rms"] <= .015
                and native_error["worst_row_relative_rms"] <= .030),
        sequence_rows=rows, visual_rows=len(image_rows), repeat_exact=actual["repeat_exact"],
        native_default=native_error, native_math=metrics(native, math),
        reference_default_math=metrics(expected, math), stages=stages,
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    binary, model, report = map(Path, sys.argv[1:4])
    try:
        with torch.inference_mode():
            result = compare(binary, model)
    except Exception as error:
        loc = error.__traceback__
        while loc.tb_next is not None:
            loc = loc.tb_next
        result = dict(passed=False, error_type=type(error).__name__,
                      site=loc.tb_frame.f_code.co_name, line=loc.tb_lineno)
    with report.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    raise SystemExit(not result["passed"])
