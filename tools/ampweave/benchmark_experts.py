"""Compare one real AmpWeave layer with the installed native EXL3 control."""

import argparse
import ctypes as c
import json
from pathlib import Path
import statistics as stats
import sys
import traceback

import torch
from safetensors import safe_open


def median(values):
    return stats.median(values)


def error(actual, expected):
    delta = actual.float() - expected.float()
    return (delta.norm() / expected.float().norm().clamp_min(1e-10)).item()


class Weights(c.Structure):
    _fields_ = [(name, c.c_void_p) for name in (
        "gate_up", "gate_up_scale", "kept", "columns", "down", "down_scale")]


class Candidate:
    def __init__(self, library, block, layer, shape):
        lib = c.CDLL(str(library))
        self.run = lib.ampweave_experts
        self.run.argtypes = [c.c_void_p, c.POINTER(Weights)] + [c.c_void_p] * 5 + [
            c.c_size_t, *([c.c_int] * 5), c.c_float, c.c_float, c.c_int]
        self.run.restype = c.c_int
        self.size = lib.ampweave_expert_workspace
        self.size.argtypes = [c.c_int] * 5
        self.size.restype = c.c_size_t
        self.shape = tuple(shape[k] for k in ("count", "hidden", "intermediate", "top_k"))
        self.keep = []
        prefix = f"model.llm.layers.{layer}.mlp.experts."
        with safe_open(block / f"ampweave-layer-{layer:03}.safetensors", framework="pt", device=0) as f:
            for part in ("gate_up.q", "gate_up.scale", "gate_up.kept", "gate_up.columns", "down.q", "down.scale"):
                self.keep.append(f.get_tensor(prefix + part))
        self.weights = Weights(*(x.data_ptr() for x in self.keep))

    def case(self, x, ids, route, path):
        indices = ids.to(torch.int32).contiguous()
        result = torch.empty_like(x)
        shape = len(x), *self.shape
        buf = torch.empty(self.size(*shape), device=x.device, dtype=torch.uint8)

        def run():
            status = self.run(torch.cuda.current_stream().cuda_stream, c.byref(self.weights),
                              x.data_ptr(), indices.data_ptr(), route.data_ptr(), result.data_ptr(),
                              buf.data_ptr(), buf.numel(), *shape, 4., 25., path)
            if status:
                raise RuntimeError(f"AmpWeave CUDA launch returned {status}")
            return result

        return run

    def reference(self, x, ids, route):
        e, h, i, top_k = self.shape
        q, gs, kept, cols, w, ds = self.keep
        packed = x[:, cols.long()].float()
        values = torch.empty((len(x), top_k, h), device=x.device, dtype=torch.float32)
        for expert in ids.unique().tolist():
            row, slot = torch.where(ids == expert)
            gate_q = q[expert].permute(0, 1, 3, 2, 4).reshape(2 * i, h - 32)
            g = (packed[row, :h - 32] @ gate_q.float().T) * gs[expert].flatten()
            g = g + packed[row, h - 32:] @ kept[expert].reshape(2 * i, 32).float().T
            g, u = g.chunk(2, dim=-1)
            mid = (4 * (g / 4).tanh() * g.sigmoid() * 25 * (u / 25).tanh()).bfloat16()
            down_q = w[expert].permute(0, 2, 1, 3).reshape(h, i)
            values[row, slot] = (mid.float() @ down_q.float().T) * ds[expert] * route[row, slot, None]
        return values.sum(dim=1).bfloat16()


def time_pair(control, candidate, repetitions):
    def graph(call):
        for _ in range(3):
            call()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            result = call()
        return g, result

    base, base_out = graph(control)
    test, test_out = graph(candidate)
    for _ in range(4):
        base.replay()
        test.replay()
    torch.cuda.synchronize()

    def sample(g):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(repetitions):
            g.replay()
        b.record()
        b.synchronize()
        return a.elapsed_time(b) * 1000 / repetitions

    runs = [[sample(base), sample(test), sample(base)] for _ in range(6)]
    a = median([v for x, _, y in runs for v in (x, y)])
    b = median([v for _, v, _ in runs])
    return {"control_us": a, "candidate_us": b, "speedup": a / b,
            "paired_speedup": median(min(x, y) / v for x, v, y in runs), "samples": runs}


def run(args):
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one device for this layer benchmark")
    sys.path.insert(0, str(args.control_runtime))
    import packed_runtime  # loads the control's pinned dependencies
    from native_experts import NativeExperts

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    reserved = args.device_budget_mib << 20
    torch.cuda.set_per_process_memory_fraction(reserved / torch.cuda.get_device_properties(0).total_memory)
    manifest = json.loads((args.block / "ampweave.json").read_text())
    shape = manifest["experts"]
    layer = args.layer
    if manifest["layers"] != [layer]:
        raise ValueError("The pack does not match the requested physical layer")

    prefix = f"layer{layer}"
    with safe_open(args.capture, framework="pt", device=0) as cap:
        x = cap.get_tensor(prefix + ".input").reshape(-1, shape["hidden"]).bfloat16().contiguous()
        idx = cap.get_tensor(prefix + ".indices").reshape(len(x), shape["top_k"]).long().contiguous()
        weights = cap.get_tensor(prefix + ".route_weights").reshape_as(idx).float().contiguous()
    with safe_open(args.control / f"layer-{layer:02}.safetensors", framework="pt", device=0) as f:
        control = NativeExperts(f, layer, "cuda:0")
    if control.gate_up.bitrate != 8 or control.down.bitrate != 8:
        raise ValueError("The control must use 8 bpw experts at the selected layer")
    control.group_prefill = True
    candidate = Candidate(args.library, args.block, layer, shape)

    # Device copy counts both the read and write directions of HBM traffic.
    data = torch.empty(128 << 20, device="cuda", dtype=torch.uint8).zero_()
    copy = torch.empty_like(data)
    starts = torch.cuda.Event(enable_timing=True)
    ends = torch.cuda.Event(enable_timing=True)
    copy.copy_(data)
    starts.record()
    for _ in range(32):
        copy.copy_(data)
    ends.record()
    ends.synchronize()
    bandwidth = 2 * data.numel() * 32 / (starts.elapsed_time(ends) * 1e6)
    del copy, data

    results = {}
    for label, start, rows in (("c1", 19, 1), ("c2", 83, 2), ("prefill256", 128, 256)):
        t = x[start:start + rows]
        ids = idx[start:start + rows]
        route = weights[start:start + rows]
        ref = candidate.reference(t, ids, route)
        base = lambda: control(t, ids, route)
        base_out = base()
        paths = [(2, "bf16")]
        if rows <= 2:
            paths.insert(0, (1, "direct"))
        else:
            paths.append((3, "int8"))
        outcomes = {}
        for path, name in paths:
            trial = candidate.case(t, ids, route, path)
            output = trial().clone()
            repeated = trial()
            correctness = {"vs_packed_dequant_rel_l2": error(output, ref),
                           "vs_exl3_rel_l2": error(output, base_out),
                           "deterministic": torch.equal(output, repeated),
                           "finite": torch.isfinite(output).all().item()}
            if not (correctness["deterministic"] and correctness["finite"]
                    and correctness["vs_packed_dequant_rel_l2"] <= 0.005):
                raise ValueError(f"{label}/{name} failed reference arithmetic: {correctness}")
            outcomes[name] = correctness | time_pair(base, trial, 48 if rows < 3 else 16)
        gate = 1.15 if rows <= 2 else 1.0 / 1.05
        best = max(outcomes, key=lambda k: outcomes[k]["paired_speedup"])
        results[label] = {"rows": rows, "paths": outcomes, "best": best,
                          "gate": gate, "passed": outcomes[best]["paired_speedup"] >= gate}
    device = torch.cuda.get_device_properties(0)
    return {"layer": layer, "compute": [device.major, device.minor], "gpu_name": device.name,
            "vram_bytes": device.total_memory, "driver_copy_gbs": bandwidth,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "control_rate": 8, "shapes": results,
            "passed": all(x["passed"] for x in results.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("block", "control", "control-runtime", "library", "capture", "out"):
        parser.add_argument(f"--{k}", type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--device-budget-mib", type=int, default=6144)
    args = parser.parse_args()
    try:
        with torch.inference_mode():
            report = run(args)
    except Exception as exc:
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        report = {"passed": False, "error": type(exc).__name__, "message": str(exc)[:360],
                  "failure_site": f"{Path(frame.filename).name}:{frame.lineno}"}
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    if "error" in report:
        sys.exit(1)
