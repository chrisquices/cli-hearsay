#!/usr/bin/env bash
set -euo pipefail

# Keep only the two chunks on disk. GitHub limits each asset to 2 GiB.
parts=$(mktemp -d .build/archive.XXXXXXXX)
zip -q -1 -X -j - dist/hearsay | split -b 1900000000 -a 1 - "$parts/"
test -s "$parts/b" && test ! -e "$parts/c" || { echo "Expected two ZIP parts" >&2; exit 1; }

# Use the same native extraction path as the download instructions.
expected=$(openssl dgst -sha256 < dist/hearsay)
actual=$(cat "$parts/a" "$parts/b" | /usr/bin/tar -xOf - hearsay | openssl dgst -sha256)
if [[ "$actual" != "$expected" ]]; then
    echo "Extracted executable differs from dist/hearsay" >&2
    exit 1
fi
mv "$parts/a" dist/hearsay.zip.001
mv "$parts/b" dist/hearsay.zip.002
rmdir "$parts"
