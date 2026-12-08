"""Exercise a standalone AmpWeave server in one admitted GPU window."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import re
import struct
import subprocess
import tempfile
import zlib
from time import monotonic, sleep
from urllib import request, error


MODEL = "inkling-2-mini-derisked-ampweave-v1"


def png(rgb, size=160):
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    raw = (b"\x00" + bytes(rgb) * size) * size
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return "data:image/png;base64," + base64.b64encode(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT",zlib.compress(raw)) + chunk(b"IEND",b"")
    ).decode()


def request_json(port, path, payload=None, timeout=75):
    data = None if payload is None else json.dumps(payload).encode()
    req = request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                          headers={"Content-Type": "application/json"})
    with request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
        return json.loads(raw) if raw else None


def readiness(port, proc):
    deadline = monotonic() + 240
    while monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"engine exited during load ({proc.returncode})")
        try:
            request_json(port, "/readyz", timeout=2)
            return
        except (OSError, error.HTTPError):
            sleep(.4)
    raise TimeoutError("engine did not become ready")


def run(args, stage):
    bundle = args.checkpoint
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if not gpu.startswith("GPU-") or "," in gpu:
        raise RuntimeError("one admitted GPU UUID is required")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [str(args.engine), "serve", "--model-dir", str(bundle), "--snapshot-lock", str(bundle / "snapshot.lock.json"),
           "--device", gpu, "--bind", f"127.0.0.1:{port}", "--max-context", str(args.context),
           "--kv-tokens", str(args.kv), "--max-running", "2", "--vram-limit-mib", str(args.vram_limit)]
    with tempfile.TemporaryFile(dir=args.out.parent) as diagnostic:
        env = {**os.environ, "LD_LIBRARY_PATH": args.cuda_lib + ":" + os.environ.get("LD_LIBRARY_PATH", "")}
        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=diagnostic, env=env) as proc:
            failed = False
            try:
                stage["step"] = "readiness"
                start = monotonic()
                readiness(port, proc)
                stage["load_seconds"] = round(monotonic() - start, 3)
                stage["step"] = "model_identity"
                assert request_json(port, "/v1/models")["data"][0]["id"] == MODEL

                def chat(text, n=96, tools=None):
                    t = monotonic()
                    payload={"model":MODEL,"messages":[{"role":"user","content":text}],
                             "temperature":0,"max_tokens":n}
                    if tools: payload["tools"]=tools
                    result = request_json(port, "/v1/chat/completions",
                        payload)
                    return result["choices"][0], result["usage"], monotonic() - t

                def content(choice):
                    return choice["message"].get("content") or ""

                def says(choice, *accepted):
                    return any(re.search(r"\b"+word+r"\b",content(choice),re.IGNORECASE) for word in accepted)

                stage["step"] = "generation"
                answer, used, wall = chat("What is two plus two? Reply with the number only.")
                stage["generation"] = {"correct": says(answer,"4","four"), "usage": used, "wall_seconds": wall,
                    "visible_chars":len(content(answer)),"finish":answer["finish_reason"]}
                stage["step"] = "prefix"
                prefix = "The following is synthetic filler. " + "red blue green teal " * 160
                prompt = prefix + "\nWhat is three plus three? Reply with only the number."
                a, usage1, w1 = chat(prompt)
                b, usage2, w2 = chat(prompt)
                same = content(a)==content(b) and a["finish_reason"]==b["finish_reason"]
                stage["prefix"] = {"identical": same, "cold": usage1, "warm": usage2, "wall_seconds": [w1,w2]}
                cached = usage2.get("prompt_tokens_details", {}).get("cached_tokens", 0)
                stage["prefix"]["passed"]=same and cached>0
                stage["step"] = "mixed_requests"
                with ThreadPoolExecutor(2) as pool:
                    calls = [pool.submit(chat, f"{prefix}\nWhat is {n} plus {n}? Reply with only the number.")
                             for n in (2,4)]
                    values = [f.result() for f in calls]
                stage["mixed_requests"] = [{"usage": u, "wall_seconds": t, "correct": says(v,*expected)}
                    for (v,u,t),expected in zip(values,(("4","four"),("8","eight")),strict=True)]
                if args.multimodal:
                    stage["step"] = "vision"
                    cases=[]
                    for color,rgb in (("red",(255,0,0)),("blue",(0,0,255))):
                        pixels=[{"type":"image_url","image_url":{"url":png(rgb)}},
                                {"type":"text","text":"What is the main color in this image? Reply with one word."}]
                        result,u,t=chat(pixels,n=64)
                        cases.append({"correct":says(result,color),"usage":u,"wall_seconds":t})
                    stage["vision"]=cases
                    stage["step"]="tools"
                    mock=[{"type":"function","function":{"name":"lookup_color","description":"Returns the color for an object",
                          "parameters":{"type":"object","properties":{"object":{"type":"string"}},"required":["object"]}}}]
                    result,u,t=chat("Use lookup_color to look up the color of a banana.",tools=mock)
                    found=result["message"].get("tool_calls") or []
                    stage["tools"]={"correct": any(x["function"]["name"]=="lookup_color" for x in found), "usage":u}
                stage["step"] = "complete"
                stage["passed"] = (stage["generation"]["correct"] and stage["prefix"]["passed"]
                    and all(v["correct"] for v in stage["mixed_requests"])
                    and all(v["correct"] for v in stage.get("vision", [])) and stage.get("tools",{"correct":True})["correct"])
            except Exception:
                failed = True
                raise
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=90)
                if failed:
                    diagnostic.seek(0)
                    stage["engine_error"] = diagnostic.read(4096).decode(errors="replace")[-1024:]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("engine","checkpoint","out"):
        cli.add_argument(f"--{flag}", type=Path, required=True)
    cli.add_argument("--context", type=int, default=4096)
    cli.add_argument("--multimodal",action="store_true")
    cli.add_argument("--kv", type=int, default=8192)
    cli.add_argument("--vram-limit", type=int, default=32768)
    cli.add_argument("--cuda-lib", default="/usr/local/cuda/lib64")
    args = cli.parse_args()
    result = {"passed": False}
    try:
        run(args, result)
    except Exception as exc:
        result.update(error=type(exc).__name__, message=str(exc)[:360])
    with args.out.open("x") as stream:
        json.dump(result,stream,indent=2)
        stream.write("\n")
    if not result["passed"]:
        raise SystemExit(1)
