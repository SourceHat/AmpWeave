"""Check native Q8 paging and attention against Inkling's reference operator."""

import argparse
import ctypes as c
import json
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

import torch
from benchmark_experts import error, time_pair


class Cache(c.Structure):
    _fields_ = [(name,c.c_void_p) for name in ("key", "value", "key_scale", "value_scale")]


class Shape(c.Structure):
    _fields_ = [(name,c.c_int) for name in ("rows", "q_heads", "kv_heads", "base", "window", "extent", "splits")] + [("position",c.c_void_p)]


def attention_entry(lib):
    attn = lib.ampweave_inkling_q8_attention
    attn.argtypes = [c.c_void_p] * 4 + [c.POINTER(Cache)] * 2 + [c.c_void_p] * 5 + [c.POINTER(Shape)]
    return attn


def compare(args):
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU")
    torch.cuda.set_per_process_memory_fraction((6 << 30) / torch.cuda.get_device_properties(0).total_memory)
    sys.path.insert(0, str(args.reference))
    import q8_attention
    from kv_pool import pack_rows, Rows

    lib = c.CDLL(str(args.library))
    pack = lib.ampweave_inkling_q8_pack
    pack.argtypes = [c.c_void_p] * 3 + [c.POINTER(Cache), c.c_int, c.c_int]
    attn = attention_entry(lib)
    prefill = attention_entry(c.CDLL(str(args.prefill_control))) if args.prefill_control else None
    commit = lib.ampweave_inkling_q8_commit
    commit.argtypes = [c.c_void_p] + [c.POINTER(Cache)] * 2 + [c.c_void_p] + [c.c_int] * 4 + [c.c_void_p]
    gen = torch.Generator(device="cuda").manual_seed(170)

    def normal(shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen)

    def random_rows(n):
        vals = [torch.randint(-127, 128, (n, 8, 128), device="cuda", generator=gen, dtype=torch.int8) for _ in range(2)]
        scales = [torch.rand((n, 8, 4), device="cuda", generator=gen, dtype=torch.float16) * .02 for _ in range(2)]
        return Rows(*vals, *scales)

    def to_c(rows):
        return Cache(*(getattr(rows,k).data_ptr() for k in ("k", "v", "ks", "vs")))

    def launch(f, *values):
        code = f(torch.cuda.current_stream().cuda_stream, *values)
        if code:
            raise RuntimeError(f"CUDA launch error {code} in {f.__name__}")

    report = []
    if prefill:
        cases = ((0,0,32),(255,0,47),(1300,1024,256),(32759,0,256),(131071,0,256),(474744,0,256))
    elif args.short_splits:
        cases = ((1023,1024,1),(2031,0,1),(4095,0,1))
    else:
        cases = ((0,0,32),(255,0,2),(2047,0,8),(1023,1024,8),(1300,1024,8),(475000,0,1))
    for base, window, rows in cases:
        end = base + rows
        n = (end + 255)//256
        ids = torch.arange(n - 1, -1, -1, device="cuda", dtype=torch.int32)
        old = random_rows(window or n * 256)
        key, value = normal((rows,8,128)), normal((rows,8,128))
        pre = pack_rows(key,value)
        pending = Rows(*(torch.empty_like(getattr(pre,k)) for k in ("k","v","ks","vs")))
        old_c, pending_c = to_c(old), to_c(pending)
        launch(pack, key.data_ptr(), value.data_ptr(), c.byref(pending_c), rows, 8)
        for name in ("k","v","ks","vs"):
            if not torch.equal(getattr(pre,name), getattr(pending,name)):
                raise ValueError(f"Q8 packing mismatch at {base}; {name}")
        extent = 1024 if prefill else 128
        query, relative, sinks = normal((rows,24,128)), normal((rows,24,extent)), normal((rows,24))
        shape = Shape(rows, 24, 8, base, window, extent, min(256,(end+4095)//4096) if rows < 3 and not window else 1)
        output = torch.empty_like(query)
        capacity = max(shape.splits, 16 if args.short_splits else 2 if prefill else 1)
        parts = torch.empty((capacity,rows,24,128),device="cuda",dtype=torch.float32)
        peak = torch.empty((capacity,rows,24),device="cuda",dtype=torch.float32)
        mass = torch.empty_like(peak)
        sequence = SimpleNamespace(lengths={("target",0):base}, limit=end, slot=0, table=ids,
                                   window=lambda *_: window, pool=SimpleNamespace(rows={("target",0):old}))

        def control():
            return q8_attention.attention(query,sequence,"target",0,pre,128 ** -.5,relative,sinks)

        def attend(op, out):
            launch(op, query.data_ptr(), relative.data_ptr(), sinks.data_ptr(), c.byref(old_c),
                   c.byref(pending_c), ids.data_ptr(), out.data_ptr(), parts.data_ptr(),
                   peak.data_ptr(), mass.data_ptr(), c.byref(shape))
            return out

        def candidate():
            return attend(attn, output)

        if prefill:
            gold = torch.empty_like(output)

            def compare_layout():
                return attend(prefill, gold)

            for count in ((1, 2) if base == 32759 else (1,)):
                shape.splits = count
                ref = compare_layout()
                actual = candidate()
                if not torch.isfinite(actual).all() or not torch.equal(actual.view(torch.int16), ref.view(torch.int16)):
                    raise ValueError(f"Prefill bit mismatch at {base}, {count} splits: relative L2 {error(actual, ref)}")
            shape.splits = 1
            reference_error = error(candidate(), control()) if base in (0, 1300) else None
            if reference_error is not None and reference_error > 0.004:
                raise ValueError(f"Prefill reference mismatch at {base}: relative L2 {reference_error}")
            timing = time_pair(compare_layout, candidate, 2 if base >= 131071 else 12) if not window else None
            report.append(dict(position=base, rows=rows, window=window, exact=True,
                               relative_l2=reference_error, timing=timing))
            continue

        err = error(candidate(),control())
        if not torch.isfinite(output).all() or err > 0.004:
            raise ValueError(f"Attention reference mismatch at position {base}: relative L2 {err}")
        if args.short_splits:
            def variant(n):
                shape.splits=n
                return candidate()
            gold=variant(1).clone()
            splits={}
            for n in (2,4,8,16):
                rel=error(variant(n),gold)
                splits[n]={"relative_l2":rel,**time_pair(lambda:variant(1),lambda:variant(n),120)}
            report.append(dict(position=base,rows=rows,window=window,splits=splits))
            continue
        timing = time_pair(control,candidate,24) if base == 475000 else None
        launch(commit,c.byref(old_c),c.byref(pending_c),ids.data_ptr(),rows,8,base,window,None)
        positions = torch.arange(base,end,device="cuda")
        dest = (positions % window) if window else (ids[positions // 256] * 256 + positions % 256)
        for name in ("k","v","ks","vs"):
            if not torch.equal(getattr(old,name)[dest],getattr(pre,name)):
                raise ValueError(f"Q8 page commit mismatch at {base}; {name}")
        report.append(dict(position=base, rows=rows, window=window, relative_l2=err, timing=timing))
    return {"passed": True, "cases": report}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("reference","library","out"):
        p.add_argument(f"--{flag}", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--short-splits",action="store_true")
    mode.add_argument("--prefill-control",type=Path,help="Compare global prefill with the current AmpWeave library")
    args = p.parse_args()
    try:
        with torch.inference_mode():
            report = compare(args)
    except Exception as exc:
        f = traceback.extract_tb(exc.__traceback__)[-1]
        report = {"passed":False,"failure_site":f"{Path(f.filename).name}:{f.lineno}",
                  "error":type(exc).__name__,"message":str(exc)[:360]}
    with args.out.open("x") as stream:
        json.dump(report,stream,indent=2)
        stream.write("\n")
    if not report["passed"]:
        sys.exit(1)
