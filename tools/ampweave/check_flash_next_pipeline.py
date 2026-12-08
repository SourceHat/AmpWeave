"""Verify full text-trunk residency, prefix restoration, and two greedy streams."""

import json
from pathlib import Path
import re
import subprocess
import sys


def fixture_tokens(model, vision=False):
    from jinja2 import Environment
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path(model) / "tokenizer.json"))
    env = Environment(trim_blocks=True, lstrip_blocks=True)

    def fail(message):
        raise ValueError(message)

    env.globals["raise_exception"] = fail
    template = env.from_string((Path(model) / "chat_template.jinja").read_text())

    def prompt(text):
        rendered = template.render(
            messages=[{"role": "user", "content": text}], tools=None,
            add_generation_prompt=True, enable_thinking=False,
        )
        return tok.encode(rendered, add_special_tokens=False).ids

    body = "This paragraph describes a blue box on a desk. "
    long = next(x for n in range(14, 70)
                if 265 <= len(x := prompt(body * n + "What color is the box? Answer with one word.")) <= 450)
    cases = [long, prompt("What is 41 plus 1? Answer with digits only."),
             prompt("On a clear day, what color is the sky? Answer with one word.")]
    if vision:
        # Keep the image entirely within the page that the warm request restores.
        filler = "This is a simple image with a flat background. " * 28
        cases.append(prompt([{"type": "image"}, {"type": "text", "text": filler
                             + "What exact color is the image? One word only."}]))
    return tok, cases


def run(binary, model, args, out):
    tok, cases = fixture_tokens(model, "--vision-smoke" in args)
    with subprocess.Popen([binary, model, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as p:
        p.stdin.write(json.dumps(cases).encode())
        p.stdin.close()
        p.stdin = None
        status = p.stdout.readline()
        if status:
            out.write_text(json.dumps({"pass": False, "loaded": json.loads(status)}, indent=2) + "\n")
        messages, errors = p.communicate(timeout=1500)
        if p.returncode:
            codes = re.findall(rb"native status (-?\d+)", errors)
            return {"pass": False, "exit_code": p.returncode, "loaded": bool(status),
                    "native_status": [int(x) for x in codes],
                    "sites": [x for x in ("place", "load Flash", "allocation", "budget", "CUDA",
                                          "recurrent", "injection", "sparse", "transport", "layer",
                                          "snapshot", "prefix", "reserve", "PLE", "vocabulary")
                              if x.lower().encode() in errors.lower()]}
    loaded, scores = json.loads(status), json.loads(messages)
    a, b = (tok.decode(ids, skip_special_tokens=True).strip().lower()
            for ids in scores.pop("generated"))
    math_pass = re.search(r"\b\d+\b", a)
    math_pass = bool(math_pass and math_pass[0] == "42")
    color_pass = bool(re.search(r"\bblue\b", b))
    restore, cold = scores["restored"], scores["unchunked"]
    vision = scores.get("vision")
    if vision is not None:
        vision["color_checks"] = [bool(re.search(rf"\b{color}\b", tok.decode(ids, skip_special_tokens=True).lower()))
                                  for ids, color in zip(vision.pop("generated"), ("blue", "red"), strict=True)]
        saved = vision["restore"]
        vision["pass"] = (all(vision["color_checks"]) and saved["exact"] == saved["score_count"]
                          and vision["image_change"]["relative_rms"] > 0.01)
    result = {"pass": math_pass and color_pass and restore["exact"] == restore["score_count"]
                      and cold["top_matches"] and cold["relative_rms"] <= 0.015
                      and (vision is None or vision["pass"]),
              "checks": [math_pass, color_pass], "input_lengths": [len(x) for x in cases],
              "slots_exercised": 5, "loaded": loaded, **scores}
    return result


if __name__ == "__main__":
    binary, model, dest, *args = sys.argv[1:]
    out = Path(dest)
    try:
        result = run(binary, model, args, out)
    except (AssertionError, OSError, RuntimeError, KeyError, ValueError, StopIteration,
            subprocess.SubprocessError, TypeError, ImportError) as error:
        result = {"pass": False, "error_type": type(error).__name__,
                  "locations": [x.name for x in __import__("traceback").extract_tb(error.__traceback__)[-4:]]}
    out.write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(not result["pass"])
