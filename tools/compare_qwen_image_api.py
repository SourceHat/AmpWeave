"""Compare both native attention paths with the original Qwen Image pipeline."""

import argparse
import base64
from http.client import HTTPConnection
import io
import json
import os
from pathlib import Path
import signal
import subprocess
from time import monotonic, sleep

from diffusers import QwenImage21Pipeline
import numpy as np
from PIL import Image
import torch


def reference(width, height, salt):
    y, x = np.indices((height, width))
    rgb = np.stack((3*x+y+salt, x+5*y+2*salt, 2*x+y+3*salt), axis=-1)
    return Image.fromarray(rgb.astype(np.uint8))


def encoded(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return {"b64_json": base64.b64encode(buffer.getvalue()).decode("ascii")}


def native(args, cases, flash):
    def call(path, request=None):
        client = HTTPConnection("127.0.0.1", args.port, timeout=310)
        try:
            client.request(
                "GET" if request is None else "POST", path,
                body=None if request is None else json.dumps(request).encode(),
                headers={"Content-Type": "application/json"},
            )
            response = client.getresponse()
            return response.status, json.loads(response.read())
        finally:
            client.close()

    script = args.command + (["--reference-flash"] if flash else [])
    start = monotonic()
    worker = subprocess.Popen(script, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        while monotonic() - start < 200:
            if worker.poll() is not None:
                raise RuntimeError("native worker exited")
            try:
                if call("/health")[0] == 200:
                    break
            except OSError:
                pass
            sleep(.3)
        else:
            raise TimeoutError("native readiness")
        ready = monotonic() - start
        output = []
        for width, height, steps, seed, prompt, refs in cases:
            req = dict(model="Qwen/Qwen-Image-2.1", prompt=prompt, size=f"{width}x{height}",
                       seed=seed, steps=steps)
            path = "/v1/images/generations"
            if refs:
                path = "/v1/images/edits"
                req["images"] = [encoded(im) for im in refs]
            status, response = call(path, req)
            assert status == 200
            stats = response["ampweave"]
            assert stats["seed"] == seed and stats["input_image_count"] == len(refs)
            data = base64.b64decode(response["data"][0]["b64_json"], validate=True)
            with Image.open(io.BytesIO(data)) as im:
                assert im.size == (width, height) and im.format == "PNG"
                im.load()
                output.append((im.copy(), stats["generation_seconds"]))
    finally:
        if worker.poll() is None:
            worker.send_signal(signal.SIGTERM)
        exit_status = worker.wait(timeout=90)
    assert exit_status == 0
    return output, ready


def measure(im, reference):
    a, b = (np.asarray(image.convert("RGBA"), dtype=np.float64) for image in (im, reference))
    delta = float(np.sqrt(np.mean((a - b) ** 2)))
    level = float(np.sqrt(np.mean((b - 127.5) ** 2)))
    match = im.size == reference.size and im.mode == reference.mode
    return dict(pixel_rms_levels=delta, relative_rms=delta / level, output_format_matches=match,
                passed=match and delta <= 0.01 * level)


def compare(args, mark):
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    job = os.environ.get("AMPWEAVE_JOB_ID", os.environ.get("MESHIFY_JOB_ID", "")).strip()
    if not (job and uuid.startswith("GPU-") and "," not in uuid):
        raise RuntimeError("expected one managed device")
    cases = [
        (1024, 1024, 8, 18651, "A paper lantern reflected in a garden pond", []),
        (1024, 1024, 40, 7249, "Merge these patterns into one blue stained-glass window",
         [reference(1024, 1024, 19), reference(1280, 832, 41)]),
    ]
    if args.candidate_only:
        baseline, ready_a = [None] * len(cases), None
    else:
        mark("flashinfer")
        baseline, ready_a = native(args, cases, False)
    mark("flashattention")
    candidate, ready_b = native(args, cases, True)
    mark("reference_load")
    start = monotonic()
    model = QwenImage21Pipeline.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, local_files_only=True,
    ).to("cuda")
    model.set_progress_bar_config(disable=True)
    torch.cuda.synchronize()
    ready_ref = monotonic() - start
    results = []
    for (w, h, steps, seed, prompt, refs), a, b in zip(cases, baseline, candidate, strict=True):
        torch.cuda.reset_peak_memory_stats()
        start = monotonic()
        mark("reference_edit" if refs else "reference_generation")
        image = model(
            prompt=prompt, width=w, height=h, image=refs or None, num_inference_steps=steps,
            output_resolution=1024, true_cfg_scale=1.0,
            generator=torch.Generator("cuda").manual_seed(seed),
        ).images[0]
        torch.cuda.synchronize()
        reference_seconds = monotonic() - start
        result = dict(
            size=[w, h], references=len(refs), steps=steps,
            flashattention=dict(seconds=b[1], **measure(b[0], image)),
            reference_seconds=reference_seconds,
            reference_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        if a is not None:
            result["flashinfer"] = dict(seconds=a[1], **measure(a[0], image))
        results.append(result)
    return dict(
        passed=all(row["flashattention"]["passed"] for row in results), cases=results,
        startup_seconds=dict(flashinfer=ready_a, flashattention=ready_b, reference=ready_ref),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-only", action="store_true")
    parser.add_argument("report", type=Path)
    parser.add_argument("port", type=int)
    parser.add_argument("model", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    phase = "setup"
    began = monotonic()

    def progress(name):
        global phase
        phase = name
        with args.report.with_name("progress.jsonl").open("a") as out:
            out.write(json.dumps(dict(phase=name, elapsed_s=monotonic() - began)) + "\n")

    try:
        with torch.inference_mode():
            result = compare(args, progress)
    except Exception as error:
        loc = error.__traceback__
        while loc.tb_next is not None:
            loc = loc.tb_next
        result = dict(passed=False, phase=phase, error_type=type(error).__name__,
                      site=loc.tb_frame.f_code.co_name, line=loc.tb_lineno)
    with args.report.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    raise SystemExit(not result["passed"])
