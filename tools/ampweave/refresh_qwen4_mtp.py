"""Build a Qwen4 serving view with an official MTP-only update."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

INDEX = "model.safetensors.index.json"
CHUNK = 16 << 20


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def header(path):
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 2 <= size <= min(100_000_000, path.stat().st_size - 8):
            raise ValueError(f"invalid safetensors header: {path.name}")
        tensors = json.loads(f.read(size))
    tensors.pop("__metadata__", None)
    spans = sorted(t["data_offsets"] for t in tensors.values())
    end = 0
    for lo, hi in spans:
        if lo != end or hi <= lo:
            raise ValueError(f"noncontiguous safetensors data: {path.name}")
        end = hi
    if end + size + 8 != path.stat().st_size:
        raise ValueError(f"invalid safetensors length: {path.name}")
    return size + 8, tensors


def span(base, tensor):
    lo, hi = tensor["data_offsets"]
    return base + lo, hi - lo


def check_layout(a, b, name):
    if (a["dtype"], a["shape"], span(0, a)[1]) != (b["dtype"], b["shape"], span(0, b)[1]):
        raise ValueError(f"tensor layout changed: {name}")


def transfer_blocks(src, offset, size):
    src.seek(offset)
    while size:
        data = src.read(min(size, CHUNK))
        if not data:
            raise EOFError("truncated tensor payload")
        size -= len(data)
        yield data


def check_source(old, new, manifest, names):
    """Check official file hashes and prove the unchanged tensor payloads."""
    contents = {}
    changed = set()
    for name, record in manifest["changed_weight_shards"].items():
        if Path(name).name != name:
            raise ValueError("expected flat upstream shard names")
        a, b = old / name, new / name
        if b.stat().st_size != record["bytes"] or sha(b) != record["sha256"]:
            raise ValueError(f"upstream hash mismatch: {name}")
        old_base, old_entries = header(a)
        new_base, new_entries = header(b)
        if old_entries.keys() != new_entries.keys():
            raise ValueError(f"upstream tensor index changed: {name}")
        with a.open("rb") as src, b.open("rb") as dst:
            for key, old_tensor in old_entries.items():
                tensor = new_entries[key]
                check_layout(old_tensor, tensor, key)
                old_at, size = span(old_base, old_tensor)
                new_at, _ = span(new_base, tensor)
                match = all(x == y for x, y in zip(
                    transfer_blocks(src, old_at, size), transfer_blocks(dst, new_at, size), strict=True,
                ))
                if key.startswith("mtp."):
                    if key in contents or names.get(key) != name:
                        raise ValueError(f"unexpected MTP tensor: {key}")
                    contents[key] = (b, tensor, new_at, size)
                    if not match:
                        changed.add(key)
                elif not match:
                    raise ValueError(f"upstream changed a target tensor: {key}")
    if contents.keys() != names.keys() or not changed:
        raise ValueError("upstream update did not supply every MTP tensor")
    return contents, changed


def make_view(base, old, new, manifest, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    original = read(old / INDEX)["weight_map"]
    original = {key: file for key, file in original.items() if key.startswith("mtp.")}
    weights = read(base / INDEX)["weight_map"]
    locations = {key: file for key, file in weights.items() if key.startswith("mtp.")}
    if locations.keys() != original.keys() or not locations:
        raise ValueError("local and official MTP tensor indexes differ")
    tensors, changed = check_source(old, new, manifest, original)
    # Published packs don't include the converter's local verification record.
    seal = manifest.get("base_pack")
    if seal is None:
        seal = read((base / INDEX).resolve().parent / "verified.json")
    elif sha(base / INDEX) != seal["index_sha256"]:
        raise ValueError("the base pack index does not match the pinned release")
    if seal["source_revision"] != manifest["target_source_revision"]:
        raise ValueError("saved target revision does not match the draft update")
    hashes = {}
    with TemporaryDirectory(dir=output.parent, prefix=".mtp-") as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir(mode=0o750)
        mixed = set(locations.values())
        for f in base.iterdir():
            if f.name not in mixed:
                (stage / f.name).symlink_to(f.resolve(strict=True))
        for name in sorted(mixed):
            if Path(name).name != name:
                raise ValueError("expected flat local shard names")
            src, dst = base / name, stage / name
            if sha(src) != seal["weight_files"][name]["sha256"]:
                raise ValueError(f"sealed local weight hash mismatch: {name}")
            shutil.copyfile(src, dst)
            start, entries = header(dst)
            with dst.open("r+b") as f:
                for key in sorted(entries):
                    if locations.get(key) != name:
                        continue
                    new_path, tensor, pos, size = tensors[key]
                    check_layout(entries[key], tensor, key)
                    at, _ = span(start, entries[key])
                    with new_path.open("rb") as dep:
                        f.seek(at)
                        for data in transfer_blocks(dep, pos, size):
                            f.write(data)
                        f.flush()
                        if not all(x == y for x, y in zip(
                            transfer_blocks(f, at, size), transfer_blocks(dep, pos, size), strict=True,
                        )):
                            raise ValueError(f"draft copy could not be verified: {key}")
            if set(entries).intersection(locations) != {k for k, n in locations.items() if n == name}:
                raise ValueError(f"draft index does not match the local shard: {name}")
            dst.chmod(0o440)
            hashes[name] = sha(dst)
        if "expected_output_sha256" in manifest and hashes != manifest["expected_output_sha256"]:
            raise ValueError("the updated draft shards differ from the benchmark pack")
        proof = {
            **manifest, "target_view": str(base), "target_index_sha256": sha(base / INDEX),
            "mtp_tensor_count": len(tensors), "updated_tensor_count": len(changed),
            "mtp_view_weight_sha256": hashes,
        }
        (stage / "mtp-update.json").write_text(json.dumps(proof, indent=2) + "\n")
        stage.rename(output)
    return proof


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "old", "new", "manifest", "output"):
        p.add_argument(f"--{name}", required=True, type=Path)
    args = p.parse_args()
    proof = make_view(args.base, args.old, args.new, read(args.manifest), args.output)
    print(json.dumps({k: proof[k] for k in ("mtp_tensor_count", "updated_tensor_count")}))


if __name__ == "__main__":
    main()
