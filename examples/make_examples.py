"""One step: write every synthetic example to ``examples/data/`` (git-ignored) and say what to do next.

    uv run --project . python examples/make_examples.py            (or double-click ``Make examples.bat``)
"""

from __future__ import annotations

from pathlib import Path

from generate import DEFAULT_FOLDER, make_all


def main() -> int:
    paths = make_all(DEFAULT_FOLDER)
    print(f"Synthetic examples written to {DEFAULT_FOLDER}")
    for name, path in paths.items():
        print(f"  {name:20s} {path.relative_to(DEFAULT_FOLDER.parent.parent) if path.is_relative_to(DEFAULT_FOLDER.parent.parent) else path}")
    print("\nNext: double-click Run.bat and choose one of these folders or files (see examples/README.md).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
