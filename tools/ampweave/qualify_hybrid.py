"""Validate a saved Qwen hybrid geometry in an isolated, admitted worker."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
from time import monotonic, sleep
from urllib.error import HTTPError

from tokenizers import Tokenizer

from bench_qwen_mtp import DRAFT, metrics, write_json
from long_panel import document, grade
from smoke_hybrid import check
from smoke_native import request_json


def ready(proc, port):
    start = monotonic()
    while monotonic() - start < 600:
        if proc.poll() is not None:
            raise RuntimeError("server exited before readiness")
        try:
            if request_json(port, "/health", timeout=2)["status"] == "ready":
                return monotonic() - start
        except (HTTPError, OSError):
            pass
        sleep(1)
    raise TimeoutError("server load timed out")


def retrieve(args, prompt, words):
    start = monotonic()
    result = request_json(args.port, "/v1/chat/completions", {
        "model": args.model, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 48, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
    }, timeout=7200)
    choice = result["choices"][0]
    output = choice["message"]["content"] or ""
    usage = result["usage"]
    return output, {
        "correct": grade(output, words)[0],
        "input": usage["prompt_tokens"],
        "output": usage["completion_tokens"],
        "cached": usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
        "finish": choice["finish_reason"],
        "wall_s": monotonic() - start,
    }


def check_api(args):
    def chat(messages, **extra):
        result = request_json(args.port, "/v1/chat/completions", {
            "model": args.model, "messages": messages, "max_tokens": 192,
            "temperature": 0, **extra,
        }, timeout=180)
        return result["choices"][0]

    def user(text):
        return {"role": "user", "content": text}

    reasoning = chat([user("What is six times seven? Work it out and give the answer.")],
                     reasoning_effort="low")["message"]
    thought = reasoning.get("reasoning_content") or ""
    visible = reasoning.get("content") or ""
    split = bool(thought.strip()) and "</think>" not in visible and "</think>" not in thought
    result = {"reasoning_channel": split, "answer_correct": bool(re.search(r"\b42\b", visible))}

    tools = [{"type": "function", "function": {"name": "lookup_fixture",
        "description": "Look up the label of a synthetic fixture by its key.",
        "parameters": {"type": "object", "properties": {"key": {"type": "string"}},
                       "required": ["key"], "additionalProperties": False}}}]
    prompt = user("Use lookup_fixture with key atlas. Return its label and do not guess.")
    call = chat([prompt], tools=tools, enable_thinking=False)
    message = call["message"]
    invoked = message.get("tool_calls") or []
    result["tool_call_correct"] = (call["finish_reason"] == "tool_calls" and len(invoked) == 1
        and invoked[0]["function"]["name"] == "lookup_fixture"
        and json.loads(invoked[0]["function"]["arguments"]) == {"key": "atlas"})
    result["tool_result_correct"] = False
    if result["tool_call_correct"]:
        response = {"role": "tool", "tool_call_id": invoked[0]["id"],
                    "content": '{"label":"tamarind"}'}
        final = chat([prompt, message, response], tools=tools, enable_thinking=False)
        result["tool_result_correct"] = bool(re.search(
            r"\btamarind\b", final["message"].get("content") or "", re.I))
    return result


def exercise(args, report):
    def stage(name):
        report["stage"] = name
        write_json(args.out, report)

    stage("concurrency")
    report["smoke"] = check(args.port, args.model, args.parallel)
    report["draft"] = {k: metrics(args.port).get(k, 0) for k in DRAFT}
    if not (report["smoke"]["passed"] and report["draft"][DRAFT[1]] > 0):
        return False
    if args.api_check:
        stage("api")
        report["api"] = check_api(args)
        if not all(report["api"].values()):
            return False
    if args.smoke_only:
        return True
    stage("cold_context")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    target = args.context - 1024
    doc = document(tokenizer, target, 1281, ("snowdrop", "cardamom", "millstone"))
    if args.long_parallel == 1:
        cold, report["cold"] = retrieve(args, doc.text, doc.words)
    else:
        second = document(tokenizer, target, 4109, ("woodlark", "tamarind", "sundial"))
        peak = 0
        with ThreadPoolExecutor(2) as workers:
            jobs = [workers.submit(retrieve, args, case.text, case.words) for case in (doc, second)]
            while not all(job.done() for job in jobs):
                peak = max(peak, metrics(args.port).get("active", 0))
                sleep(1)
            cold, report["cold"] = jobs[0].result()
            _, companion = jobs[1].result()
        report["cold_pair"] = {"peak_active": peak, "companion": companion}
        if peak != 2 or not companion["correct"] or companion["cached"] != 0:
            return False
    stage("restored_context")
    warm, report["restored"] = retrieve(args, doc.text, doc.words)
    report["exact_restore"] = cold == warm
    stage("extended_context")
    _, report["extended"] = retrieve(
        args, doc.text + "Keep the same response format and key order.\n", doc.words,
    )
    return (report["exact_restore"]
            and report["cold"]["cached"] == 0
            and all(report[side]["correct"] and target - 128 <= report[side]["input"] <= args.context
                    and report[side]["finish"] in ("stop", "length")
                    for side in ("cold", "restored", "extended"))
            and min(report["restored"]["cached"], report["extended"]["cached"]) >= target - 512)


def drain(proc, port):
    while proc.poll() is None:
        try:
            rows = metrics(port)
            if rows["active"] == 0 and rows["queued"] == 0:
                break
        except (HTTPError, OSError, KeyError):
            break
        sleep(1)
    if proc.poll() is None:
        proc.terminate()
    _, stderr = proc.communicate(timeout=60)
    return stderr.decode("utf8", "replace")[-8192:]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--tokenizer", required=True, type=Path)
    cli.add_argument("--model", required=True)
    cli.add_argument("--port", required=True, type=int)
    cli.add_argument("--parallel", required=True, type=int, choices=(2, 4, 8))
    cli.add_argument("--long-parallel", type=int, choices=(1, 2), default=1)
    cli.add_argument("--context", required=True, type=int)
    cli.add_argument("--smoke-only", action="store_true")
    cli.add_argument("--api-check", action="store_true")
    cli.add_argument("server", nargs=argparse.REMAINDER)
    args = cli.parse_args()
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if (not uuid.startswith("GPU-") or "," in uuid or args.out.exists()
            or len(args.server) < 2 or args.server[0] != "--"):
        cli.error("one admitted GPU, a fresh report and a server command are required")
    report = {"stage": "loading", "passed": False, "context": args.context, "slots": args.parallel}
    write_json(args.out, report)
    with subprocess.Popen(args.server[1:], stdin=subprocess.DEVNULL,
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as proc:
        try:
            report["load_s"] = ready(proc, args.port)
            memory = subprocess.check_output(
                ["nvidia-smi", "-i", uuid, "--query-gpu=memory.used",
                 "--format=csv,noheader,nounits"], text=True, timeout=8,
            )
            report["ready_memory_mib"] = int(memory.strip())
            report["passed"] = exercise(args, report)
        except Exception as error:
            report["error_type"] = type(error).__name__
            if isinstance(error, HTTPError):
                report["http_status"] = error.code
        finally:
            detail = drain(proc, args.port)
            report["exit_code"] = proc.returncode
            report["native_codes"] = [int(x) for x in re.findall(r"native status (\d+)", detail)]
            report["driver_codes"] = re.findall(r"CUDA_ERROR_[A-Z0-9_]+", detail)
            report["error_sites"] = [name for fragment, name in {
                "invalid Qwen hybrid runtime geometry": "geometry",
                "snapshot digest mismatch": "snapshot_digest",
                "unsupported prefill chunk": "prefill_chunk",
                "Qwen hybrid VRAM budget shortfall": "memory_plan",
                "invalid Qwen forward batch": "forward_geometry",
                "Qwen gated delta scan": "recurrent_scan",
                "invalid gated delta checkpoint span": "recurrent_checkpoint",
                "paged Q8 attention": "paged_attention",
                "non-finite device logits": "logits",
            }.items() if fragment in detail]
    report["last_stage"] = report.pop("stage")
    report["stage"] = "complete" if report["passed"] and report["exit_code"] == 0 else "failed"
    write_json(args.out, report)
    return report["stage"] == "complete"


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
