"""Compare complete answers on deterministic Inkling hold-out cases."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

from benchmark_native import control_payload, launch, port
from long_panel import digest
from smoke_native import MODEL, request_json
from visible_decode import verify_inputs


@dataclass(frozen=True, repr=False)
class Case:
    name: str
    prompt: str
    expected: str | dict | list


def cases():
    fixed = (
        Case("arithmetic_discount", "An item costs 80 units. Take off 25%, then add 10% sales tax. Return only the integer final price.", "66"),
        Case("arithmetic_clock", "Add 47 minutes to 09:48. Return only the result in HH:MM notation.", "10:35"),
        Case("arithmetic_fraction", "A bag originally has 54 marbles. Remove one third, then remove half of what remains. Reply with only the number left.", "18"),
        Case("arithmetic_lcm", "What is the least common multiple of 12 and 21? Reply with only the number.", "84"),
        Case("arithmetic_balance", "A store has 13 boxes with 8 pencils each. It sells 29 pencils and receives 17. Reply with only the number now in stock.", "92"),
        Case("arithmetic_calendar", "Assume today is Monday. What weekday is it nine days from today? Reply with the weekday only in uppercase English.", "WEDNESDAY"),
        Case("code_slice", "Give only the integer printed by this Python code: print(sum([3, 1, 4, 1, 5][1::2]))", "2"),
        Case("code_filter", "Give only the integer printed by this Python code: print(sum(x*x for x in range(6) if x % 2))", "35"),
        Case("code_reverse", "Give only the letters printed by this Python code: print('ampere'[::-2])", "eem"),
        Case("code_zip", "Give only the integer printed by this Python code: print(sum(x-y for x,y in zip([6, 9, 12], [1, 2])))", "12"),
        Case("code_dict", "What integer does this Python code print? Output only that integer. d = {'a': 5}; d['a'] += d.get('b', 2); print(d['a'] * 3)", "21"),
        Case("code_bitshift", "Evaluate the Python expression (9 << 2) ^ 5. Give only the resulting integer.", "33"),
        Case("language_spanish", "Eva tiene 19 libros y presta 7. Luego compra 4. Responde solo con el numero de libros que tiene ahora.", "16"),
        Case("language_french", "Le train A arrive a 13:12 et le train B arrive a 13:03. Quel train arrive en premier? Reponds uniquement par A ou B.", "B"),
        Case("language_german", "Mira hat drei rote und sieben blaue Karten. Wie viele Karten hat sie insgesamt? Antworte nur mit der Zahl.", "10"),
        Case("language_italian", "Il codice della scatola verde e V42. Il codice della scatola blu e B17. Scrivi solo il codice della scatola verde.", "V42"),
        Case("structured_order", "Given account amounts A=14, B=8, C=19, output only the JSON array of account letters from lowest to highest amount.", ["B", "A", "C"]),
        Case("structured_extract", "Read this ticket: status OPEN, owner Mira, retries 2. Return only a JSON object with keys status, owner, retries. Use an integer for retries.", {"status": "OPEN", "owner": "Mira", "retries": 2}),
        Case("structured_logic", "All members with a badge can enter. Oak has a badge and Pine does not. These are the only entry rules. Return only JSON with keys Oak and Pine and boolean values indicating who can enter.", {"Oak": True, "Pine": False}),
        Case("structured_totals", "A list has 4 pears, 3 limes, then 5 more pears. Return only a JSON object with keys pears and limes and integer totals.", {"pears": 9, "limes": 3}),
    )
    archive = []
    for n, first, last in ((1, "R41", "K92"), (2, "T68", "J54"),
                           (3, "C64", "M53"), (4, "G26", "D17")):
        header = f"Archive {n}: keep the original and final approved seals separate. Original approved seal: {first}.\n"
        first_half = "The storage entry is complete; it has no approved seal.\n" * (65 + 5 * n)
        middle = f"A proposal marked rejected had seal Z{n}9. The final approved seal is {last}.\n"
        last_half = "The inventory entry is complete; it has no approved seal.\n" * (61 + 5 * n)
        prompt = (header + first_half + middle + last_half
                  + "Return only a JSON object with keys original and final, containing the two approved seals.")
        archive.append(Case(f"archive_{n}", prompt, {"original": first, "final": last}))
    return (*fixed, *archive)


def unique_object(pairs):
    decoded = dict(pairs)
    if len(decoded) != len(pairs):
        raise ValueError("duplicate JSON key")
    return decoded


def exact_answer(content, expected):
    if not isinstance(content, str):
        return False
    if isinstance(expected, str):
        return content.strip() == expected
    try:
        value = json.loads(content, object_pairs_hook=unique_object)
        return json.dumps(value, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True)
    except (ValueError, TypeError):
        return False


def compare(reference, candidate):
    names = {case.name for case in cases()}
    if set(reference) != names or set(candidate) != names:
        raise ValueError("quality case set differs from the hold-out panel")
    lost = sorted(name for name in names if reference[name]["correct"] and not candidate[name]["correct"])
    gained = sorted(name for name in names if candidate[name]["correct"] and not reference[name]["correct"])
    return {"control_correct": sum(row["correct"] for row in reference.values()),
            "ampweave_correct": sum(row["correct"] for row in candidate.values()),
            "cases": len(names), "lost_cases": lost, "gained_cases": gained,
            "no_lost_cases": not lost}


def run(args):
    with args.out.open("x"):
        pass
    report = {"state": "preparing", "arms": {}, "idle_chunk": args.idle_chunk}

    def save():
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(args.out)

    save()
    try:
        panel_cases = cases()
        sizes = verify_inputs(args, [(case.prompt, case.expected) for case in panel_cases],
                              targets=[None] * len(panel_cases))
        report.update(inputs={case.name: size for case, size in zip(panel_cases, sizes, strict=True)},
                      control_payload=control_payload(args.control, 8.29))
        if args.fixtures_only:
            report["state"] = "fixtures_verified"
            save()
            return 0
        report.update(state="running", engine_sha256=digest(args.engine))
        for name, native in (("control", False), ("ampweave", True)):
            report["active"] = name
            panel = report["arms"][name] = {}
            save()
            endpoint = port()
            with launch(args, native, endpoint, idle_chunk=args.idle_chunk, capture_diagnostics=False):
                for case in panel_cases:
                    result = request_json(endpoint, "/v1/chat/completions", {
                        "model": MODEL, "messages": [{"role": "user", "content": case.prompt}],
                        "temperature": 0, "seed": 100, "reasoning_effort": "none", "max_tokens": 256,
                    }, timeout=180)
                    choice = result["choices"][0]
                    usage = result["usage"]
                    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens")
                    correct = choice["finish_reason"] == "stop" and exact_answer(
                        choice["message"].get("content"), case.expected)
                    panel[case.name] = {"correct": correct, "input": usage["prompt_tokens"],
                                        "output": usage["completion_tokens"], "cached": cached}
                    save()
        a, b = (report["arms"][name] for name in ("control", "ampweave"))
        if not all(a[name]["input"] == b[name]["input"] == report["inputs"][name]
                   and a[name]["cached"] == b[name]["cached"] == 0 for name in a):
            report.update(state="diagnostic", active=None)
            save()
            return 1
        score = compare(a, b)
        report.update(state="measured", active=None, comparison=score)
        save()
        return 0 if score["no_lost_cases"] else 1
    except Exception as error:
        report.update(state="failed", error=type(error).__name__)
        save()
        return 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("checkpoint", "control", "renderer", "out"):
        cli.add_argument(f"--{flag}", type=Path, required=True)
    for flag in ("engine", "control-python", "control-server"):
        cli.add_argument(f"--{flag}", type=Path)
    cli.add_argument("--idle-chunk", type=int, choices=(256, 512, 1024), default=512)
    cli.add_argument("--cuda-lib", default="/usr/local/cuda-13.1/lib64")
    cli.add_argument("--fixtures-only", action="store_true")
    args = cli.parse_args()
    if not args.fixtures_only and not (args.engine and args.control_python and args.control_server):
        cli.error("evaluation requires --engine, --control-python and --control-server")
    args.long = False
    args.gpu_greedy = True
    raise SystemExit(run(args))
