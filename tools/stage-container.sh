#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    printf 'Usage: sh tools/stage-container.sh NEW_DIRECTORY\n' >&2
    exit 2
fi

repo=$(CDPATH="" cd -- "$(dirname -- "$0")/.." && pwd)
binary=${CARGO_TARGET_DIR:-"$repo/target"}/release/ampweave
native=${AMPWEAVE_NATIVE_DEPS:-"$repo/.work/native-input"}
if [ ! -x "$binary" ] || [ ! -s "$native/revisions.txt" ] || [ ! -d "$native/licenses" ]; then
    printf 'Build the native release and stage its dependency notices first.\n' >&2
    exit 1
fi

umask 022
target=$(dirname -- "$(dirname -- "$binary")")
metadata=$(mktemp "$target/.metadata.XXXXXXXX")
trap 'rm -f -- "$metadata"' EXIT
cargo metadata --manifest-path "$repo/Cargo.toml" --format-version 1 --locked --offline \
    --features ampweave/native > "$metadata"
python3 -B "$repo/tools/stage-release.py" --container --source "$repo" \
    --target-dir "$target" --native-deps "$native" --cargo-metadata "$metadata" --out "$1"
