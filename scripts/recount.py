"""Check that every number in README.md sits in the generated results section.

Outside the section, code blocks and inline code are skipped (commands and file names); any other number
fails the check, so a figure cannot be typed into the prose by hand.
"""

import re
import sys
from pathlib import Path

BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"
NUMBER = re.compile(r"(?<![A-Za-z_\d.])\d+(?:[.,]\d+)?")


def hand_written(readme: str) -> str:
    head, rest = readme.split(BEGIN)
    _, tail = rest.split(END)
    text = head + "\n" + tail
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    return re.sub(r"`[^`]*`", "", text)


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "README.md")
    found = []
    for i, line in enumerate(hand_written(path.read_text(encoding="utf-8")).splitlines(), 1):
        found += [(i, m.group(), line.strip()) for m in NUMBER.finditer(line)]
    if found:
        for _, num, line in found:
            print(f"number outside the generated section: {num!r} in: {line}")
        sys.exit(1)
    print("no hand-typed numbers outside the generated section")


if __name__ == "__main__":
    main()
