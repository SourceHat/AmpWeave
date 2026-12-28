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
context=$1
mkdir -- "$context"
mkdir -- "$context/native-notices"
cp -- "$repo/Containerfile" "$repo/LICENSE" "$repo/NOTICE" "$repo/THIRD_PARTY.md" \
    "$binary" "$context/"
cp -- "$native/revisions.txt" "$context/native-revisions.txt"
cp -R -- "$native/licenses/." "$context/native-notices/"
chmod 0555 "$context/ampweave"
