"""Small held-out, locally scored serving checks. Reports carry no text."""
import json
import re
from urllib import request

from smoke_native import MODEL, request_json


def evaluate(port):
    checks = [
        ("multiplication", "What is 17 times 23? Give only the number.", "391"),
        ("fraction", "Write 18/24 in lowest terms as a fraction.", "3/4"),
        ("average", "What is the mean of 7, 9, and 20? Reply with one integer.", "12"),
        ("ordering", "A is older than B. C is younger than B. What is the youngest person's letter?", "C"),
        ("code_slice", "Give the single integer printed by Python: print(sum([8, 3, 2, 1][1:3])).", "5"),
        ("code_list", "Give the single integer printed by Python: print(len({x % 3 for x in range(10)})).", "3"),
        ("code_dict", "Give the single integer printed by Python: print(dict(a=5).get('q', 11)).", "11"),
        ("reverse", "Reverse the string 'korp'. Reply with the resulting string alone.", "prok"),
        ("labels", "The symbol for green is veki and for blue is nolb. Give the symbol for blue only.", "nolb"),
        ("potassium", "What is the chemical symbol for potassium? Give only the symbol.", "K"),
        ("extension", "What is the standard three-letter extension for a portable network graphics image?", "PNG"),
        ("retrieval", "The first passcode is vermilion. " + ("Other notes are irrelevant. " * 270)
         + "The second passcode is cobalt. " + ("More notes are irrelevant. " * 270)
         + "Give the first passcode alone.", "vermilion"),
    ]
    rows = {}
    for name,prompt,expected in checks:
        answer = request_json(port,"/v1/chat/completions",{
            "model":MODEL,"messages":[{"role":"user","content":prompt}],"temperature":0,
            "reasoning_effort":"none","max_tokens":128,
        },timeout=180)
        content=(answer["choices"][0]["message"].get("content") or "").strip()
        rows[name] = bool(re.search(r"(?<![A-Za-z0-9])"+re.escape(expected)+r"(?![A-Za-z0-9])",content,re.IGNORECASE))
    return {"passed":sum(rows.values()),"total":len(rows),"cases":rows}


def cancel_once(port):
    data=json.dumps({"model":MODEL,"messages":[{"role":"user","content":
        "List a thousand separate small integers. " + ("Count carefully. " * 150)}],
        "max_tokens":512, "stream":True,"temperature":0}).encode()
    req=request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",data=data,
                        headers={"Content-Type":"application/json"})
    with request.urlopen(req,timeout=60) as reply:
        assert reply.readline().startswith(b"data:")
    # The subsequent request must be admitted and return a token despite the closed stream.
    probe=request_json(port,"/v1/chat/completions",{"model":MODEL,
        "messages":[{"role":"user","content":"Answer briefly: what is five plus five?"}],
        "max_tokens":96,"temperature":0},timeout=60)
    return bool(probe["usage"]["completion_tokens"] and probe["choices"][0]["message"].get("content"))
