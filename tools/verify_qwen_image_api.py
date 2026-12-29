#!/usr/bin/env python3
"""Exercise native image serving without saving any inputs or renders."""
import base64
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import io
import json
from pathlib import Path
import socket
import sys
from time import monotonic, sleep

from PIL import Image


GEN = "/v1/images/generations"
EDIT = "/v1/images/edits"


def check(port, name, alias, saved_sizes):
    def call(path, data=None, raw=None, mime="application/json"):
        conn = HTTPConnection("127.0.0.1", port, timeout=300)
        try:
            http_method = "GET" if data is None and raw is None else "POST"
            if data is not None:
                raw = json.dumps(data).encode()
            conn.request(http_method, path, body=raw, headers={"Content-Type": mime})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    means = dict(status_model=call("/health")[1].get("model"))
    assert means["status_model"] == name and call("/v1/models")[1]["data"][0]["id"] == name
    base = dict(model=alias, prompt="A red ceramic cup with one yellow flower",
                size="256x256", seed=87, steps=6)
    assert call(EDIT, base)[0] == 400 and call(GEN, dict(base, n=2))[0] == 400

    def unpack(result, width, height, references):
        status, body = result
        assert status == 200, status
        stats = body["ampweave"]
        assert stats["model"] == name and stats["input_image_count"] == references
        raw = base64.b64decode(body["data"][0]["b64_json"], validate=True)
        with Image.open(io.BytesIO(raw)) as out:
            out.load()
            assert out.format == "PNG" and out.size == (width, height) and out.mode in ("RGB", "RGBA")
            assert any(lo != hi for lo, hi in out.convert("RGB").getextrema())
        return raw, stats["generation_seconds"]

    images = []
    for width, height, shift in ((320, 256, 13), (256, 320, 177)):
        with Image.new("RGB", (width, height)) as img:
            img.putdata([((x + shift) % 256, (y + shift) % 256, (x + y) % 256)
                         for y in range(height) for x in range(width)])
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            images.append(buf.getvalue())
    encoded = [dict(b64_json=base64.b64encode(img).decode()) for img in images]
    if saved_sizes:
        edit_base = dict(model=alias, prompt=base["prompt"], seed=base["seed"])
        for route, body, width, height, count, label in [
            (GEN, edit_base, 2048, 2048, 0, "generate_2048_40"),
            (EDIT, dict(edit_base, images=encoded), 2048, 2048, 2, "edit_2048_40"),
            (EDIT, dict(edit_base, images=encoded*2, size="1024x1024", steps=6),
             1024, 1024, 4, "edit_1024_four"),
        ]:
            result = call(route, body)
            if result[0] != 200:
                return dict(passed=False, failed_case=label, status=result[0], **means)
            _, elapsed = unpack(result, width, height, count)
            assert result[1]["ampweave"]["steps"] == body.get("steps", 40)
            means[label + "_s"] = elapsed
        return dict(passed=True, **means)

    first, gen_s = unpack(call(GEN, base), 256, 256, 0)
    repeat, _ = unpack(call(GEN, base), 256, 256, 0)
    different, _ = unpack(call(GEN, dict(base, seed=88)), 256, 256, 0)
    assert first == repeat and first != different
    means.update(generation_s=gen_s, repeat_exact=True, different_seed=True)

    edit, edit_s = unpack(call(EDIT, dict(base, images=encoded)), 256, 256, 2)
    boundary = "aw-image-probe"
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
             for k, v in base.items()]
    parts.extend(
        f'--{boundary}\r\nContent-Disposition: form-data; name="image[]"; filename="r.png"\r\n'
        f"Content-Type: image/png\r\n\r\n".encode() + data + b"\r\n" for data in images
    )
    parts.append(f"--{boundary}--\r\n".encode())
    form = call(EDIT, raw=b"".join(parts), mime=f"multipart/form-data; boundary={boundary}")
    other, _ = unpack(form, 256, 256, 2)
    assert other == edit and other != first
    means.update(two_reference_edit_s=edit_s, multipart_matches_json=True)

    def wait_busy(value, limit):
        deadline = monotonic() + limit
        while monotonic() < deadline:
            if call("/health")[1]["busy"] == value:
                return True
            sleep(.04)
        return False

    with ThreadPoolExecutor(1) as worker:
        request = worker.submit(call, GEN, dict(base, size="1024x1024", steps=8))
        assert wait_busy(True, 10) and call(GEN, base)[0] == 429
        _, pilot_s = unpack(request.result(), 1024, 1024, 0)
    means.update(busy_429=True, pilot_1024_s=pilot_s)

    data = json.dumps(dict(base, size="1024x1024", steps=60)).encode()
    header = (f"POST {GEN} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
              f"Content-Length: {len(data)}\r\n\r\n").encode()
    with socket.create_connection(("127.0.0.1", port), timeout=10) as peer:
        peer.sendall(header + data)
        assert wait_busy(True, 10)
    started = monotonic()
    drained = wait_busy(False, 10)
    means.update(disconnect_drained=drained, drain_s=monotonic()-started)
    if not drained:
        assert wait_busy(False, 120)
    after, _ = unpack(call(GEN, base), 256, 256, 0)
    means["post_disconnect_exact"] = after == first
    return dict(passed=drained and means["post_disconnect_exact"], **means)


if __name__ == "__main__":
    try:
        result = check(int(sys.argv[1]), sys.argv[2], sys.argv[3], "--saved-sizes" in sys.argv[5:])
    except Exception as error:
        loc = error.__traceback__
        while loc.tb_next is not None:
            loc = loc.tb_next
        result = dict(passed=False, error_type=type(error).__name__,
                      site=loc.tb_frame.f_code.co_name, line=loc.tb_lineno)
    with Path(sys.argv[4]).open("x") as report:
        json.dump(result, report, indent=2, allow_nan=False)
        report.write("\n")
    raise SystemExit(not result["passed"])
