"""Feed the same tokens as the full pipeline test; save numeric diagnostics only."""

import json
from pathlib import Path
import re
import subprocess
import sys

from check_flash_next_pipeline import fixture_tokens


def run(binary, model, args):
    _, cases = fixture_tokens(model)
    process = subprocess.run([binary, model, *args], input=json.dumps(cases).encode(),
                             capture_output=True, timeout=600)
    if process.returncode:
        return {"completed": False, "exit_code": process.returncode,
                "native_status": list(map(int, re.findall(rb"native status (-?\d+)", process.stderr))),
                "sites": [s for s in ("Flash Next", "CUDA", "allocation", "layer", "PLE", "GEMM")
                          if s.lower().encode() in process.stderr.lower()]}
    return {"completed": True, **json.loads(process.stdout)}


if __name__ == "__main__":
    binary, model, dest, *args = sys.argv[1:]
    try:
        result = run(binary, model, args)
    except (ValueError, ImportError, OSError, subprocess.SubprocessError) as error:
        result = {"completed": False, "error_type": type(error).__name__}
    Path(dest).write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(not result["completed"])
