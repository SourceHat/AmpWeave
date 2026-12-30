"""Assemble an offline AmpWeave release candidate without distributing weights."""

import argparse
import gzip
from hashlib import file_digest, sha256
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import tomllib
from release_sbom import inventory


BINARIES = ("ampweave", "ampweave-tools", "ampweave-replay", "examples/inkling_tokens")
TOOLS = (
    "benchmark_experts.py", "benchmark_native.py", "benchmark_overlap.py", "benchmark_prefill_http.py",
    "benchmark_release.py",
    "benchmark_q8.py", "capture_moments.py", "check_chat.py", "check_long_render.py", "check_systemone.py", "fixture.py",
    "long_panel.py", "moments.py", "quality.py", "quality_exact.py",
    "qwen4-k8-mtp.json", "refresh_qwen4_mtp.py", "retrieval_panel.py",
    "smoke_native.py", "visible_decode.py",
)
FIXTURE = (
    "ampweave-layer-000.safetensors", "ampweave.json", "calibration.json",
    "model.safetensors.index.json", "snapshot.lock.json",
)
README = """# AmpWeave binary distribution

This archive contains the Linux x86-64 engine, converter, replay tool,
fixture renderer, format documents, and benchmarks. It contains no model
checkpoint except the small synthetic conformance fixture.

The engine includes the static CUDA 13.1 runtime under NVIDIA's terms.
It uses CUDA 13.1 cuBLAS and a compatible NVIDIA driver. Put your CUDA
library directory on LD_LIBRARY_PATH if the system loader cannot find it.
The engine and converter do not require Python to run. The fixture reader
and the comparator scripts use Python.

From the extracted directory:

    sha256sum -c SHA256SUMS
    ./bin/ampweave --version
    ./bin/ampweave doctor --build-only
    python3 -B tools/ampweave/fixture.py fixtures/ampweave-v1
    python3 -B tools/ampweave/fixture.py ./rebuilt-fixture --generate-with ./bin/ampweave-tools

See README.md for the first launch and docs/model-recipes.md for checkpoint
requirements. See docs/decision-and-media.md for non-chat endpoints and
docs/qualification.md for the measured limits and benchmark methodology.
Use the included binaries in bin in place of target/release build paths.
LICENSE contains the Apache License 2.0; NOTICE contains AmpWeave attribution.
THIRD_PARTY.md and notices record the bundled dependencies.
notices/engine-build.json records the engine version, SHA-256 and CUDA targets.
"""


def rust_packages(report, source, target, version):
    if Path(report["workspace_root"]).resolve() != source.resolve():
        raise ValueError("Cargo metadata uses a different workspace")
    if Path(report["target_directory"]).resolve() != target.resolve():
        raise ValueError("Cargo metadata uses a different target directory")
    nodes = {node["id"]: node for node in report["resolve"]["nodes"]}
    packages = {pkg["id"]: pkg for pkg in report["packages"]}
    members = set(report["workspace_members"])
    if any(packages[key]["version"] != version for key in members):
        raise ValueError("Cargo metadata differs from the release version")
    roots = {key for key in members if packages[key]["name"] in BINARIES[:3]}
    if len(roots) != 3:
        raise ValueError("Cargo metadata omits a release command")
    engine = next(key for key in roots if packages[key]["name"] == "ampweave")
    if "native" not in nodes[engine]["features"]:
        raise ValueError("Cargo metadata omits the engine's native feature")
    seen, todo = set(), list(roots)
    while todo:
        key = todo.pop()
        if key in seen:
            continue
        seen.add(key)
        todo += [dep["pkg"] for dep in nodes[key]["deps"]
                 if any(kind["kind"] is None for kind in dep["dep_kinds"])]
    for key in sorted(seen - members):
        yield packages[key]


def check_version(binary, version):
    output = subprocess.check_output([str(binary.resolve()), "--version"], text=True).strip()
    if output != f"{binary.name} {version}":
        raise ValueError(f"{binary.name} does not match release version {version}")


def binary_digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def native_build_info(binary, version, expected_digest):
    actual = binary_digest(binary)
    if expected_digest is not None and actual != expected_digest:
        raise ValueError("release engine does not match the qualified SHA-256")
    check_version(binary, version)
    try:
        info = json.loads(subprocess.check_output(
            [str(binary.resolve()), "doctor", "--build-only"], text=True, stderr=subprocess.PIPE,
        ))
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        raise ValueError("Cannot read the release engine's build info; check its CUDA libraries") from exc
    if not isinstance(info, dict) or info.get("native_build") is not True:
        raise ValueError("Release engine was built without native CUDA")
    if info.get("devices") is not None or info.get("cuda_toolkit") != "13.1":
        raise ValueError("expected CUDA 13.1 build metadata without device identities")
    info.update(version=version, executable_sha256=actual)
    return (json.dumps(info, sort_keys=True, indent=2) + "\n").encode()


def native_notices(native):
    expected = {"comfy-kitchen.LICENSE", "comfy-kitchen.NOTICE", "cutlass.LICENSE",
                "exllamav3.LICENSE", "flash-attention.LICENSE", "flashinfer.LICENSE",
                "flashinfer.NOTICE", "pytorch.LICENSE", "vllm.LICENSE"}
    paths = sorted((native / "licenses").iterdir())
    if {path.name for path in paths} != expected:
        raise ValueError("native notices differ from the full release set")
    for path in paths:
        if not stat.S_ISREG(path.lstat().st_mode) or not path.stat().st_size:
            raise ValueError(f"invalid native notice: {path.name}")
    return paths


def release_files(args, *, container=False):
    report = json.loads(args.cargo_metadata.read_text())
    version = tomllib.loads((args.source / "Cargo.toml").read_text())["workspace"]["package"]["version"]
    packages = list(rust_packages(report, args.source, args.target_dir, version))
    sbom = json.loads((args.source / "SBOM.spdx.json").read_text())
    expected = inventory(report, args.native_deps, sbom["creationInfo"]["created"])
    if sbom != expected:
        raise ValueError("SBOM differs from the release inputs; rerun tools/release_sbom.py")
    files = {
        "BINARY.md": README.encode(),
        "README.md": args.source / "README.md",
        "CONTRIBUTING.md": args.source / "CONTRIBUTING.md",
        "SECURITY.md": args.source / "SECURITY.md",
        "docs/assets/ampweave.svg": args.source / "docs/assets/ampweave.svg",
        "docs/assets/decode.svg": args.source / "docs/assets/decode.svg",
        "docs/assets/kv-capacity.svg": args.source / "docs/assets/kv-capacity.svg",
        "docs/assets/platform.svg": args.source / "docs/assets/platform.svg",
        "docs/assets/prefill.svg": args.source / "docs/assets/prefill.svg",
        "LICENSE": args.source / "LICENSE",
        "NOTICE": args.source / "NOTICE",
        "THIRD_PARTY.md": args.source / "THIRD_PARTY.md",
        "third_party/simd-MIT.txt": args.source / "third_party/simd-MIT.txt",
        "RELEASE.md": args.source / "RELEASE.md",
        "SBOM.spdx.json": args.source / "SBOM.spdx.json",
        "Cargo.lock": args.source / "Cargo.lock",
        "docs/ampweave-v1.md": args.source / "docs/ampweave-v1.md",
        "docs/decision-and-media.md": args.source / "docs/decision-and-media.md",
        "docs/deepseek-v41-performance.md": args.source / "docs/deepseek-v41-performance.md",
        "docs/fitq.md": args.source / "docs/fitq.md",
        "docs/glm5-next.md": args.source / "docs/glm5-next.md",
        "docs/qwen-hybrid.md": args.source / "docs/qwen-hybrid.md",
        "docs/text-sampling.md": args.source / "docs/text-sampling.md",
        "docs/inkling-measurements.md": args.source / "docs/inkling-measurements.md",
        "docs/mistral5-native.md": args.source / "docs/mistral5-native.md",
        "docs/serving.md": args.source / "docs/serving.md",
        "docs/model-support-matrix.md": args.source / "docs/model-support-matrix.md",
        "docs/model-recipes.md": args.source / "docs/model-recipes.md",
        "docs/qualification.md": args.qualification or args.source / "docs/qualification.md",
        "docs/open-source-release-plan.md": args.source / "docs/open-source-release-plan.md",
        "notices/native-revisions.txt": args.native_deps / "revisions.txt",
    }
    for name in (BINARIES[:1] if container else BINARIES):
        binary = args.target_dir / "release" / name
        if not binary.is_file() or binary.is_symlink() or not os.access(binary, os.X_OK):
            raise ValueError(f"missing release command {binary.name}")
        if name in BINARIES[1:3]:
            check_version(binary, version)
        files[f"bin/{binary.name}"] = binary
    files["notices/engine-build.json"] = native_build_info(
        files["bin/ampweave"], version, args.expected_engine_sha256)
    for name in FIXTURE:
        path = f"fixtures/ampweave-v1/{name}"
        files[path] = args.source / path
    for name in TOOLS:
        path = f"tools/ampweave/{name}"
        files[path] = args.source / path
    for license_path in native_notices(args.native_deps):
        files[f"notices/native/{license_path.name}"] = license_path

    notices = []
    manifests = {(p["name"], p["version"]): Path(p["manifest_path"]).parent
                 for p in packages}
    for pkg in packages:
        label = f'{pkg["name"]}-{pkg["version"]}'
        if not re.fullmatch(r"[-A-Za-z0-9_.+]+", label):
            raise ValueError("invalid Cargo package name or version")
        root = Path(pkg["manifest_path"]).parent.resolve()
        names = {path for path in root.iterdir()
                 if path.name.upper().startswith(("LICENSE", "COPYING", "NOTICE", "UNLICENSE", "COPYRIGHT"))
                 and path.is_file()}
        if pkg.get("license_file"):
            names.add(root / pkg["license_file"])
        if pkg["name"] == "sentencepiece-sys":
            names.update((root / "source").rglob("LICENSE"))
        archive_names = []
        for path in sorted(names):
            relative = path.resolve().relative_to(root)
            name = f"notices/rust/{label}/{relative.as_posix()}"
            files[name] = path
            archive_names.append(name)
        # Some crates in a monorepo omit the shared license from their tarballs.
        if not archive_names:
            shared = f"notices/rust/{label}/LICENSE"
            if pkg["name"] in {"jsonschema-graph", "jsonschema-regex", "jsonschema-value"}:
                files[shared] = manifests["jsonschema", pkg["version"]] / "LICENSE"
                archive_names.append(shared)
            elif (pkg["name"], pkg["version"]) in {("vsimd", "0.8.0"), ("uuid-simd", "0.8.0")}:
                files[shared] = args.source / "third_party/simd-MIT.txt"
                archive_names.append(shared)
            elif "Apache-2.0" in (pkg["license"] or "").split(" OR "):
                archive_names.append("LICENSE")
            else:
                raise ValueError(f"missing distribution notice: {label}")
        notices.append({"name": pkg["name"], "version": pkg["version"],
                        "license": pkg["license"], "notices": archive_names})
    files["notices/cargo-dependencies.json"] = (json.dumps(notices, indent=2) + "\n").encode()
    return files


def write_context(args):
    files = release_files(args, container=True)
    selected = {name: source for name, source in files.items()
                if name.startswith(("notices/", "third_party/")) or name in
                ("LICENSE", "NOTICE", "THIRD_PARTY.md", "SBOM.spdx.json")}
    selected["Containerfile"] = args.source / "Containerfile"
    selected["ampweave"] = files["bin/ampweave"]
    args.out.mkdir()
    for name, source in selected.items():
        dst = args.out / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(source, bytes):
            dst.write_bytes(source)
        else:
            if not stat.S_ISREG(source.lstat().st_mode):
                raise ValueError(f"not a regular file: {name}")
            shutil.copyfile(source, dst)
            if name == "ampweave" and binary_digest(dst) != json.loads(files["notices/engine-build.json"])["executable_sha256"]:
                raise ValueError("engine changed while staging the container")
        dst.chmod(0o555 if name == "ampweave" else 0o444)


class HashedFile:
    def __init__(self, source):
        self.source = source
        self.digest = sha256()

    def read(self, size):
        data = self.source.read(size)
        self.digest.update(data)
        return data


def add_file(tar, name, path):
    info = tarfile.TarInfo(f"ampweave/{name}")
    info.mode = 0o755 if name.startswith("bin/") else 0o644
    if isinstance(path, bytes):
        info.size = len(path)
        tar.addfile(info, io.BytesIO(path))
        return sha256(path).hexdigest()
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"archive input is not a regular file: {name}")
    info.size = before.st_size
    with path.open("rb") as source:
        hashed = HashedFile(source)
        tar.addfile(info, hashed)
        after = os.fstat(source.fileno())
        if (after.st_ino, after.st_mtime_ns, after.st_size) != (before.st_ino, before.st_mtime_ns, before.st_size):
            raise ValueError(f"archive input changed during packaging: {name}")
        return hashed.digest.hexdigest()


def write_archive(out, files):
    if out.exists():
        raise FileExistsError(out)
    with tempfile.NamedTemporaryFile(dir=out.parent, prefix=".ampweave-", delete=False) as tmp:
        try:
            with gzip.GzipFile(filename="", mode="wb", fileobj=tmp, mtime=0) as stream:
                with tarfile.open(fileobj=stream, mode="w|", format=tarfile.USTAR_FORMAT) as tar:
                    sums = []
                    for name in sorted(files):
                        digest = add_file(tar, name, files[name])
                        if name == "bin/ampweave" and digest != json.loads(files["notices/engine-build.json"])["executable_sha256"]:
                            raise ValueError("engine changed while staging the archive")
                        sums.append(f"{digest}  {name}\n")
                    add_file(tar, "SHA256SUMS", "".join(sums).encode())
            tmp.flush()
            os.link(tmp.name, out)
        finally:
            os.unlink(tmp.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "target-dir", "native-deps", "cargo-metadata", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--container", action="store_true", help="stage a minimal OCI build context")
    cli.add_argument("--qualification", type=Path, help="public qualification report (defaults to docs/qualification.md)")
    cli.add_argument("--expected-engine-sha256", help="require the exact engine digest recorded during qualification")
    args = cli.parse_args()
    if args.container:
        write_context(args)
    else:
        write_archive(args.out, release_files(args))
