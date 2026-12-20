#!/bin/sh
# Usage: vk/bench-krea2-fp8.sh [new-output-directory]
# Without an output directory, time only the four resident projections.
# GOLEM_K2_RAMPS=1 adds the four eight-step ramp variants to the image run.
# K2_HOST_MLP=1 keeps the large MLP weights in host RAM for all three renders.
set -eu
out=${1:-}
if [ -n "$out" ]; then
    mkdir "$out"
    out=$(realpath "$out")
fi
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export GOLEM_FULL_TEST=1
go test -tags k2bench -c -o "$tmp/projection" ./vk
if [ -n "$out" ]; then
    set --
    if [ "${K2_HOST_MLP:-0}" = 1 ]; then
        sed 's/return k.AddWeights(t.Raw)/if len(t.Raw) >= 90000000 {return k.AddHostWeights(t.Raw)}; return k.AddWeights(t.Raw)/' krea2/machine.go > "$tmp/machine.go"
        grep -q 'AddHostWeights(t.Raw)' "$tmp/machine.go"
        printf '{"Replace":{"%s/krea2/machine.go":"%s/machine.go"}}' "$PWD" "$tmp" > "$tmp/overlay.json"
        set -- -overlay="$tmp/overlay.json"
    fi
    go test "$@" -tags k2bench -c -o "$tmp/image" ./krea2
fi
for mode in fp16 fp8_native fp8_dynamic; do
    echo "$mode"
    export GOLEM_K2_PRECISION="$mode"
    (cd vk && "$tmp/projection" -test.v -test.run '^TestK2NativeProjection$')
    if [ -n "$out" ]; then
        mkdir "$out/$mode"
        (cd krea2 && GOLEM_KREA2_OUT="$out/$mode" "$tmp/image" -test.v -test.run '^TestNativePicture$')
    fi
done
