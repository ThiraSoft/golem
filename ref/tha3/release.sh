#!/bin/sh
# Prints the catalogue's files for the face-assets release: every asset of
# the release with its size and SHA-256, as studio/catalog.json lists them.
#
#   sh ref/tha3/release.sh ~/.cache/golem/tha3/separable_float demo-dir
#
# The first directory holds the converted networks (convert.py, upscaler.py),
# the second the demo's morgane.png, morgane_hd.png and nyx.wav. Upload them
# all with `gh release upload face-assets <files>` before pointing the
# catalogue at them.
set -eu
base=https://github.com/ThiraSoft/golem/releases/download/face-assets
entry() {
	size=$(stat -c %s "$1")
	sum=$(sha256sum "$1" | cut -c1-64)
	printf '{"url": "%s/%s", "dest": "%s/%s", "size": %s, "sha256": "%s"},\n' \
		"$base" "$(basename "$1")" "$2" "$(basename "$1")" "$size" "$sum"
}
for f in "$1"/*.safetensors; do entry "$f" tha3/separable_float; done
for f in morgane.png morgane_hd.png nyx.wav; do entry "$2/$f" tha3/demo; done
