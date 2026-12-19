#!/usr/bin/env bash
set -euo pipefail

echo "=== Reassembling split large files ==="
# Find all .part_000 files to locate split archives
find . -path './.git' -prune -o -type f -name "*.part_000" -print0 | while IFS= read -r -d '' first_part; do
  original_file="${first_part%.part_000}"
  echo "Restoring: ${original_file#./}"
  cat "${original_file}.part_"* > "$original_file"
done

echo "Done."