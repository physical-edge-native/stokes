#!/usr/bin/env bash
# Checks run by CI on Linux, macOS and Windows (and locally, with no hardware).
# The standard files exist, relative links in Markdown files resolve, and the unit tests pass.
# Requires: bash, Python 3 (python3, or python on Windows) and the packages in requirements.txt.
# Check V9 (bit for bit against Dyne) needs Rust's cargo and runs separately: python scripts/v9.py
set -euo pipefail
cd "$(dirname "$0")/.."

status=0
for f in README.md LICENSE-MIT LICENSE-APACHE CLAUDE.md changelog.d/README.md .github/CODEOWNERS; do
  if [ ! -f "$f" ]; then
    echo "missing file: $f"
    status=1
  fi
done

PYTHON=$(command -v python3 || command -v python)
"$PYTHON" scripts/check_links.py || status=1
"$PYTHON" -m unittest discover -s tests -t . || status=1

if [ "$status" -ne 0 ]; then
  echo "ci-check: FAIL"
  exit 1
fi
echo "ci-check: PASS"
