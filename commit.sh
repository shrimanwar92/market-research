#!/usr/bin/env bash
set -euo pipefail

COMMIT_MSG=""
MAX_SIZE_MB=95
CHUNK_SIZE="95M"

# Parse -m argument
while getopts "m:" opt; do
  case $opt in
    m) COMMIT_MSG="$OPTARG" ;;
    *) echo "Usage: $0 -m \"commit message\"" >&2; exit 1 ;;
  esac
done

if [[ -z "$COMMIT_MSG" ]]; then
  echo "Error: Commit message is required. Usage: $0 -m \"commit message\"" >&2
  exit 1
fi

echo "=== 1. Scanning for files larger than ${MAX_SIZE_MB}MB ==="
# Find files > 95MB, ignoring .git directory and existing chunk parts
find . -path './.git' -prune -o -type f -size +${MAX_SIZE_MB}M ! -name "*.part_*" -print0 | while IFS= read -r -d '' filepath; do
  # Strip leading ./
  clean_path="${filepath#./}"
  echo "Large file detected: $clean_path"

  # Remove old chunks if the large file was updated
  rm -f "${clean_path}.part_"*

  # Split into 95MB chunks
  echo "  -> Splitting into ${CHUNK_SIZE} chunks..."
  split -b "$CHUNK_SIZE" -d -a 3 "$clean_path" "${clean_path}.part_"

  # Ensure the original large file is in .gitignore
  touch .gitignore
  if ! grep -Fxq "$clean_path" .gitignore; then
    echo "$clean_path" >> .gitignore
    echo "  -> Added '$clean_path' to .gitignore"
  fi
done

echo "=== 2. Git Status ==="
git status

echo "=== 3. Staging & Committing ==="
git add .
if git diff --cached --quiet; then
  echo "No changes to commit."
  exit 0
fi

git commit -m "$COMMIT_MSG"

echo "=== 4. Pushing to origin main ==="
git push origin main
