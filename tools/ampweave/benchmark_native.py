"""Compare standalone AmpWeave and target-only Inkling EXL3 on one device."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import socket
from statistics import median
import struct
import subprocess
import tempfile
from time import monotonic, sleep

from smoke_native import MODEL, request_json


def control_payload(path, expected_bpw):
    index = json.loads((path / "model.safetensors.index.json").read_text())
    manifest = json.loads((path / "inkling-pack.json").read_text())
    tensors = index["weight_map"]
    total = 0
    for name in sorted(set(tensors.values())):
        if Path(name).name != name:
            raise ValueError("Invalid EXL3 shard name")
        shard = path / name
        with shard.open("rb") as stream:
            size, = struct.unpack("<Q", stream.read(8))
            if not 0 < size < min(100_000_000, shard.stat().st_size - 8):
                raise ValueError("Invalid EXL3 shard header size")
            header = json.loads(stream.read(size))
        header.pop("__metadata__", None)
        if header.keys() != {k for k, v in tensors.items() if v == name}:
            raise ValueError("EXL3 shard tensor names differ from the index")
        end = 0
        for begin, stop in sorted(v["data_offsets"] for v in header.values()):
            if begin != end or stop < begin:
                raise ValueError("EXL3 shard data offsets are not contiguous")
            end = stop
        if shard.stat().st_size != 8 + size + end:
            raise ValueError("EXL3 shard size differs from its tensor header")
        total += end
    bpw = 8 * total / manifest["target_parameters"]
    if not abs(bpw - expected_bpw) < 0.01:
        raise ValueError(f"Actual EXL3 payload is {bpw:.4f} bpw; expected {expected_bpw:.4f}")
    return {"payload_bytes": total, "effective_bpw": bpw, "source_revision": manifest["source_revision"]}


def port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0))
        return listener.getsockname()[1]


@contextmanager
def launch(args, native, server_port, *, readiness_timeout=300, idle_chunk=256,
           mixed_chunk=256, mixed_prefill_target_ms=None, capture_diagnostics=True):
    checkpoint=args.checkpoint
    device=os.environ["CUDA_VISIBLE_DEVICES"]
    if not device.startswith("GPU-") or "," in device:
        raise RuntimeError("one admitted GPU UUID is required")
    context = 524288 if args.long else 65536
    kv = 1048576 if args.long else 131072
    vram = 49152 if args.long else 36864
    if native:
        cmd=[str(args.engine),"serve","--model-dir",str(checkpoint),
             "--snapshot-lock",str(checkpoint/"snapshot.lock.json"),
             "--device",device,"--max-context",str(context),"--kv-tokens",str(kv),
             "--max-running","2","--vram-limit-mib",str(vram),"--idle-chunk",str(idle_chunk),
             "--mixed-chunk",str(mixed_chunk),
             "--bind",f"127.0.0.1:{server_port}"]
        if args.gpu_greedy: cmd.append("--gpu-greedy")
        if mixed_prefill_target_ms is not None:
            cmd += ["--mixed-prefill-target-ms", str(mixed_prefill_target_ms)]
        health="/readyz"
    else:
        cmd=[str(args.control_python),"-B",str(args.control_server),"--package",str(args.control),
             "--slots","2","--cache-tokens",str(kv),"--allocation-budget",str(vram<<20),"--enforce-allocation-budget",
             "--target-only","--grouped-expert-prefill","--fast-target-decode","--prefix-cache",
             "--prefill-chunk","256","--host","127.0.0.1","--port",str(server_port),"--model-alias",MODEL]
        health="/health"
    env={**os.environ,"LD_LIBRARY_PATH":args.cuda_lib+":"+os.environ.get("LD_LIBRARY_PATH","")}
    diagnostic = tempfile.TemporaryFile(dir=args.out.parent) if capture_diagnostics else nullcontext(None)
    with diagnostic as diag:
        stderr = diag if diag is not None else subprocess.DEVNULL
        with subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=stderr,env=env) as proc:
            start=monotonic()
            failed=False
            try:
                while monotonic()-start<readiness_timeout:
                    if proc.poll() is not None:
                        raise RuntimeError(f"server exited ({proc.returncode})")
                    try:
                        request_json(server_port,health,timeout=2)
                        model=request_json(server_port,"/v1/models",timeout=2)
                        if any(entry["id"]==MODEL for entry in model["data"]):
                            break
                    except (OSError,ValueError):
                        sleep(.5)
                else:
                    raise TimeoutError("server readiness deadline")
                yield monotonic()-start
            except Exception:
                failed=True
                raise
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=120)
                if failed and diag is not None:
                    diag.seek(0)
                    args.diag=diag.read(4096).decode(errors="replace")[-800:]


def request(port, native, comment, tokens, output, instruction=None, needle=None):
    fill=" a" if tokens>100000 else " apple"
    if needle:
        text=comment+" Ignore the filler."+fill*(tokens//2)
        text+="\nThe verification word is "+needle+".\n"+fill*(tokens-tokens//2)+"\n"
    else:
        text=comment+" Ignore the filler."+fill*tokens+"\n"
    text+=instruction or "Print the integers from 1 through 400 separated by spaces. Do not explain."
    body={"model":MODEL,"messages":[{"role":"user","content":text}],"temperature":0.0,"seed":100,
          "max_tokens":output,"reasoning_effort":"none"}
    start=monotonic()
    result=request_json(port,"/v1/chat/completions",body,timeout=2400 if tokens>100000 else 540)
    wall=monotonic()-start
    usage=result["usage"]
    timing=result["timings"] if native else result["inkling_metrics"]
    if native:
        prefill=(timing["prefill_ms"]+timing["prefill_wait_ms"])/1000.
        decode=timing["decode_ms"]/1000.
    else:
        prefill=timing["ttft_seconds"]
        decode=timing["decode_seconds"]
    n=usage["completion_tokens"]
    choice=result["choices"][0]
    content=choice["message"].get("content") or ""
    return {"input":usage["prompt_tokens"],"output":n,
            "cached":usage.get("prompt_tokens_details",{}).get("cached_tokens",0),
            "wall_s":wall,"ttft_s":prefill,"decode_s":decode,
            "decode_tps":(n-1)/decode if n>1 and decode>0 else None,
            "visible":bool(content),"needle_found":needle is None or needle.lower() in content.lower()}


def long_suite(port, native, progress):
    samples = [("Long request violet.", "woodlark"), ("Long request brown.", "sundial")]
    instruction=("State the verification word first. Then print the integers from 1 through 400 separated "
                 "by spaces. Do not explain.")
    def one(sample):
        return request(port,native,sample[0],475000-70,96,instruction,sample[1])
    cold = []
    for sample in samples:
        cold.append(one(sample))
        progress({"long_cold_completed":len(cold),"long_cold":cold})
    with ThreadPoolExecutor(2) as pool:
        start=monotonic()
        requests=[pool.submit(one,sample) for sample in samples]
        warm=[f.result() for f in requests]
        throughput=sum(x["output"] for x in warm)/(monotonic()-start)
    return {"cold":cold,"parallel":warm,"parallel_wall_tps":throughput,
            "dual_prefixes_restored":all(x["input"]>=474500 and x["cached"]>=474000 for x in warm),
            "retrieval":all(x["needle_found"] for x in cold+warm)}


def suite(args,native,progress):
    p=port()
    with launch(args,native,p) as load:
        warm=request(p,native,"Warmup",12,40)
        if args.quality_only:
            from quality import cancel_once, evaluate
            return {"load_s":load,"quality":evaluate(p),"cancel":cancel_once(p)}
        if args.long:
            return {"load_s":load,"long":long_suite(p,native,progress)}
        lengths=[2048-60]
        result={"load_s":load,"cases":{}}
        for size in lengths:
            c1=[request(p,native,f"Single synthetic case {i}.",size,96) for i in range(3)]
            with ThreadPoolExecutor(2) as run:
                start=monotonic()
                fs=[run.submit(request,p,native,f"Parallel synthetic case {i}.",size,96) for i in range(2)]
                pair=[f.result() for f in fs]
                combined=(sum(v["output"] for v in pair))/(monotonic()-start)
            result["cases"][str(size)]={"c1":c1,"c2":pair,"c2_wall_tps":combined}
        if not args.long:
            result["cold32k"]=request(p,native,"Cold synthetic prefill.",32768-60,1)
        if args.with_quality:
            progress({"performance":result})
            from quality import cancel_once, evaluate
            result.update(quality=evaluate(p),cancel=cancel_once(p))
        return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("engine","checkpoint","control-python","control-server","control","out"):
        p.add_argument(f"--{flag}",type=Path,required=True)
    p.add_argument("--cuda-lib",default="/usr/local/cuda/lib64")
    p.add_argument("--control-bpw",type=float,help="Verify the actual EXL3 tensor payload before measuring")
    p.add_argument("--long",action="store_true")
    p.add_argument("--gpu-greedy",action="store_true")
    sides=p.add_mutually_exclusive_group()
    sides.add_argument("--native-only",action="store_true",help="Measure a candidate against previously recorded controls")
    sides.add_argument("--control-only",action="store_true",help="Measure the control without loading the candidate")
    p.add_argument("--quality-only",action="store_true",help="Run the small held-out checks without timing")
    p.add_argument("--with-quality",action="store_true",help="Also check correctness and cancellation")
    args=p.parse_args()
    report={"status":"running","runs":{}}
    if args.control_bpw is not None:
        report["control_payload"]=control_payload(args.control,args.control_bpw)
    def save():
        tmp=args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report,indent=2)+"\n")
        tmp.replace(args.out)
    if args.native_only:
        runs=(("ampweave",True),)
    elif args.control_only:
        runs=(("control_before",False),)
    else:
        runs=(("control_before",False),("ampweave",True))
    if not (args.native_only or args.control_only or args.quality_only or args.long):
        runs+=(("control_after",False),)
    for name,native in runs:
        report["active"]=name
        report.pop("progress",None)
        save()
        try:
            def progress(row):
                report["progress"]=row
                save()
            report["runs"][name]=suite(args,native,progress)
        except Exception as exc:
            report.update(status="error",error=type(exc).__name__,message=str(exc)[:300],
                          diagnostic=getattr(args,"diag",None))
            save()
            raise SystemExit(1)
        save()
    report.update(status="measured",active=None)
    save()
