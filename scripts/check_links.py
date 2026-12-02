"""Check that relative links in the repository's Markdown files point to existing files.

External links (http, https, mailto) and pure anchors (#...) are not checked: CI must not depend on the
network. Links inside fenced code blocks and inline code are ignored.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINK = re.compile(r"!?\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
FENCE = re.compile(r"^\s*(```|~~~)")
INLINE_CODE = re.compile(r"`[^`]*`")
SKIP_DIRS = {".git", ".venv", "node_modules"}


def markdown_files() -> list[Path]:
    return sorted(
        p for p in ROOT.rglob("*.md") if not any(part in SKIP_DIRS for part in p.relative_to(ROOT).parts)
    )


def broken_links(path: Path) -> list[str]:
    problems = []
    in_fence = False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for target in LINK.findall(INLINE_CODE.sub("", line)):
            if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith("#"):
                continue
            file_part = target.split("#", 1)[0].split("?", 1)[0]
            if not file_part:
                continue
            base = ROOT if file_part.startswith("/") else path.parent
            if not (base / file_part.lstrip("/")).exists():
                problems.append(f"{path.relative_to(ROOT).as_posix()}:{number}: broken link: {target}")
    return problems


def main() -> int:
    files = markdown_files()
    problems = [p for f in files for p in broken_links(f)]
    for p in problems:
        print(p)
    print(f"check_links: {len(files)} Markdown files, {len(problems)} broken links")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
