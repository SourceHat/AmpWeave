"""Compare AmpWeave rendering and encoding with the local released HY4 tokenizer."""

import json
from copy import deepcopy
from pathlib import Path
import subprocess
import sys

from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template


def fixture():
    plain = [{"role": "user", "content": "Describe caf\u00e9 weights."}]
    tools = [{
        "type": "function",
        "function": {
            "name": "inspect",
            "description": "Inspect a synthetic entry.",
            "parameters": {
                "type": "object",
                "properties": {"label": {"type": "string"}, "count": {"type": "integer"}},
                "required": ["label"],
            },
        }
    }]
    calls = [{
        "id": f"fixture_{i}", "type": "function",
        "function": {"name": "inspect", "arguments": json.dumps({"label": label, "count": i})},
    } for i, label in enumerate(("007", "na\u00efve"))]
    history = [
        {"role": "system", "content": "Maintain ordering."},
        *plain,
        {"role": "assistant", "content": None, "reasoning_content": "Review the inputs.",
         "tool_calls": calls},
        {"role": "tool", "tool_call_id": "fixture_1", "content": "second"},
        {"role": "tool", "tool_call_id": "fixture_0", "content": "first"},
    ]
    continued = [
        *history,
        {"role": "assistant", "content": "Finished.", "reasoning_content": "Reconcile results."},
        {"role": "system", "content": "Another local instruction."},
        {"role": "user", "content": "One follow-up."},
    ]
    return [
        {"messages": messages, "tools": definitions, "effort": effort}
        for messages, definitions in ((plain, []), (history, tools), (continued, tools))
        for effort in (None, "high", "max")
    ]


def main():
    model, binary = map(Path, sys.argv[1:])
    template = _compile_jinja_template((model / "chat_template.jinja").read_text())
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    cases = fixture()
    proc = subprocess.run(
        [binary, model], input=json.dumps(cases), text=True, capture_output=True, check=False,
        timeout=60,
    )
    if proc.returncode:
        # Keep the comparison receipt free of message bodies or render buffers.
        print(json.dumps({"passed": False, "native_exit": proc.returncode,
                          "diagnostic_classes": [s for s in ("syntax", "unknown", "invalid",
                                                            "deserialize", "template")
                                                 if s in proc.stderr.lower()]}))
        return 1
    results = []
    for i, (case, actual) in enumerate(zip(cases, json.loads(proc.stdout), strict=True)):
        messages = deepcopy(case["messages"])
        for message in messages:
            for call in message.get("tool_calls", ()):
                call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        expected = template.render(
            messages=messages, tools=case["tools"] or None,
            add_generation_prompt=True, reasoning_effort=case["effort"] or "no_think",
        )
        ids = tokenizer.encode(expected, add_special_tokens=False).ids
        other = actual["prompt"]
        first = next((at for at, pair in enumerate(zip(expected, other))
                      if pair[0] != pair[1]), min(len(expected), len(other)))
        results.append({
            "case": i, "effort": case["effort"] or "no_think", "tokens": len(ids),
            "render_exact": other == expected, "ids_exact": actual["ids"] == ids,
            "first_different_character": None if other == expected else first,
            "expected_bytes": len(expected.encode()), "actual_bytes": len(other.encode()),
        })
    passed = all(c["render_exact"] and c["ids_exact"] for c in results)
    print(json.dumps({"passed": passed, "cases": results}, indent=2))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
