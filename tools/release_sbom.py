"""Reproducible SPDX 2.3 inventory of the locked workspace and staged CUDA sources."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import tomllib


NATIVE = {
    "vllm": ("vllm-project/vllm", "Apache-2.0"),
    "flashinfer": ("flashinfer-ai/flashinfer", "Apache-2.0"),
    "exllamav3": ("turboderp-org/exllamav3", "MIT"),
}
OPTIONAL = {
    "flash-attention": ("Dao-AILab/flash-attention", "BSD-3-Clause"),
    "cutlass": ("NVIDIA/cutlass", "BSD-3-Clause"),
    "pytorch-efficient-attention": ("pytorch/pytorch", "BSD-3-Clause"),
    "comfy-kitchen-int8": ("Comfy-Org/comfy-kitchen", "Apache-2.0"),
}
UPSTREAM = "https://github.com/SourceHat/AmpWeave"


def package(name, version, location, license_id):
    label = re.sub(r"[^A-Za-z0-9.-]", "-", f"{name}-{version}")
    return {
        "SPDXID": f"SPDXRef-Package-{label}",
        "name": name,
        "versionInfo": version,
        "downloadLocation": location,
        "filesAnalyzed": False,
        "licenseDeclared": re.sub(r"\s*/\s*", " OR ", license_id or "NOASSERTION"),
        "licenseConcluded": "NOASSERTION",
        "copyrightText": "NOASSERTION",
    }


def inventory(metadata, native, timestamp):
    root = Path(metadata["workspace_root"])
    lock = (root / "Cargo.lock").read_bytes()
    locked = {(p["name"], p["version"]): p for p in tomllib.loads(lock.decode())["package"]}
    packages, edges = {}, set()
    members = set(metadata["workspace_members"])
    for p in metadata["packages"]:
        name, version = p["name"], p["version"]
        entry = locked.pop((name, version))
        url = UPSTREAM
        if p["id"] not in members:
            if entry.get("source") != "registry+https://github.com/rust-lang/crates.io-index":
                raise ValueError(f"unrecognized dependency source: {name}")
            url = f"https://crates.io/api/v1/crates/{name}/{version}/download"
        pkg = package(name, version, url, p["license"])
        if "checksum" in entry:
            pkg["checksums"] = [{"algorithm": "SHA256", "checksumValue": entry["checksum"]}]
        packages[p["id"]] = pkg
    if locked:
        raise ValueError("metadata must cover the entire lock file (no --filter-platform)")
    for node in metadata["resolve"]["nodes"]:
        for dependency in node["dependencies"]:
            edges.add((packages[node["id"]]["SPDXID"], "DEPENDS_ON", packages[dependency]["SPDXID"]))
    workspace = {packages[k]["name"]: packages[k] for k in members}
    for pkg in workspace.values():
        edges.add(("SPDXRef-DOCUMENT", "DESCRIBES", pkg["SPDXID"]))
    pins = dict(line.split() for line in (native / "revisions.txt").read_text().splitlines())
    if not NATIVE.keys() <= pins.keys() <= (NATIVE | OPTIONAL).keys():
        raise ValueError("unknown or incomplete native inventory")
    for name, revision in pins.items():
        repo, license_id = (NATIVE | OPTIONAL)[name]
        if not re.fullmatch("[a-f0-9]{40}", revision):
            raise ValueError(f"invalid native revision: {name}")
        url = f"https://github.com/{repo}/archive/{revision}.tar.gz"
        pkg = package(name, revision, url, license_id)
        pkg["sourceInfo"] = "Selected source files only; see THIRD_PARTY.md for modifications."
        packages[name] = pkg
        edges.add((workspace["ampweave-cuda"]["SPDXID"], "DEPENDS_ON", pkg["SPDXID"]))
    ordered = sorted(packages.values(), key=lambda x: x["SPDXID"])
    if len({p["SPDXID"] for p in ordered}) != len(ordered):
        raise ValueError("duplicate SPDX package ID")
    version = workspace["ampweave"]["versionInfo"]
    identity = sha256(lock + json.dumps([ordered, sorted(edges), timestamp]).encode()).hexdigest()
    return {
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": f"AmpWeave-{version}-source",
        "documentNamespace": f"{UPSTREAM}/spdx/{version}/{identity}",
        "creationInfo": {"created": timestamp, "creators": ["Tool: AmpWeave release_sbom.py"]},
        "comment": "Cargo.lock includes build, dev and platform-specific dependencies. "
                   "Native pins cover the staged CUDA headers and kernels. Excludes weights, "
                   "host libraries and container base packages.",
        "packages": ordered,
        "relationships": [
            {"spdxElementId": src, "relationshipType": kind, "relatedSpdxElement": dst}
            for src, kind, dst in sorted(edges)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cargo_metadata", type=Path)
    parser.add_argument("--native-deps", type=Path, default=Path(".work/native-input"))
    parser.add_argument("--epoch", type=int, required=True)
    args = parser.parse_args()
    created = datetime.fromtimestamp(args.epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(json.dumps(inventory(json.loads(args.cargo_metadata.read_text()), args.native_deps, created),
                     indent=2))
