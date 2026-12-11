"""Copy the Estilo Cardiaco style package into ``src/transientkit/style/`` (vendoring).

    python dev/sync_style.py                      # from D:/DATA/01_Proyectos/estilo_cardiaco
    python dev/sync_style.py --source PATH        # from another checkout
    python dev/sync_style.py --check              # exit 1 if the vendored copy differs from the source

``estilo_cardiaco`` is the lab's own style package and is not published, so TransientKit cannot depend on it at
install time. This script copies, byte for byte (text files with LF line endings), the pieces TransientKit uses (the tokens, the component CSS,
the pre-built stylesheet, the bundled fonts with their OFL licences, and the modules ``tokens``, ``css``,
``fontfiles``, ``mpl`` and ``tk``, which import each other relatively and so work unchanged inside
``transientkit.style``). ``transientkit/style/__init__.py`` is TransientKit's own and is never overwritten.
``SOURCE.txt`` records the source folder, its commit and the SHA-256 of every copied file.

The source is only read. ``tests/test_style_vendored.py`` checks the copy against the source when the source
folder exists on the machine.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "src" / "transientkit" / "style"
DEFAULT_SOURCE = Path(r"D:\DATA\01_Proyectos\estilo_cardiaco")

#: Files copied, relative to ``<source>/src/estilo_cardiaco`` and to ``DEST`` (same layout).
FILES = (
    "LICENSE.txt",
    "tokens.json",
    "bundle.css",
    "styles/estilo_cardiaco.css",
    "tokens.py",
    "css.py",
    "fontfiles.py",
    "mpl.py",
    "tk.py",
    "fonts/FONTS.md",
    "fonts/OFL-Inter.txt",
    "fonts/OFL-Manrope.txt",
    "fonts/Inter-Regular.ttf",
    "fonts/Inter-Medium.ttf",
    "fonts/Inter-SemiBold.ttf",
    "fonts/Manrope-SemiBold.ttf",
    "fonts/Manrope-Bold.ttf",
)


def package_dir(source: Path) -> Path:
    return Path(source) / "src" / "estilo_cardiaco"


BINARY = (".ttf",)


def content(path: Path) -> bytes:
    """The bytes vendored for ``path``: text files with LF line endings (the source's index is LF, but a Windows
    working copy may hold CRLF), fonts as they are."""

    data = Path(path).read_bytes()
    return data if Path(path).suffix in BINARY else data.replace(b"\r\n", b"\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_commit(source: Path) -> tuple[str, bool]:
    """(commit, dirty) of the source checkout; ("unknown", False) when it is not a git checkout."""

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=source, capture_output=True, text=True,
                                check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--", "src/estilo_cardiaco"], cwd=source,
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False
    return commit, bool(status)


def differences(source: Path) -> list[str]:
    """The files of ``FILES`` whose vendored copy is missing or differs from the source."""

    pkg = package_dir(source)
    return [name for name in FILES
            if not (DEST / name).is_file() or (DEST / name).read_bytes() != content(pkg / name)]


def sync(source: Path) -> list[str]:
    pkg = package_dir(source)
    missing = [name for name in FILES if not (pkg / name).is_file()]
    if missing:
        raise FileNotFoundError(f"not in {pkg}: {', '.join(missing)}")
    changed = differences(source)
    for name in changed:
        target = DEST / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content(pkg / name))
    commit, dirty = source_commit(source)
    lines = [
        "Vendored copy of the Estilo Cardiaco style package (the lab's own; not published).",
        "Written by dev/sync_style.py; do not edit these files by hand: change the source and run the script again.",
        f"source: {Path(source).resolve()}",
        f"commit: {commit}" + (" (with uncommitted changes in src/estilo_cardiaco)" if dirty else ""),
        "files (sha256):",
    ]
    lines += [f"  {sha256(DEST / name)}  {name}" for name in FILES]
    (DEST / "SOURCE.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="estilo_cardiaco checkout (read only)")
    parser.add_argument("--check", action="store_true", help="only report differences")
    args = parser.parse_args(argv)
    if not package_dir(args.source).is_dir():
        print(f"source not found: {package_dir(args.source)}", file=sys.stderr)
        return 2
    if args.check:
        diff = differences(args.source)
        for name in diff:
            print(f"differs: {name}")
        return 1 if diff else 0
    changed = sync(args.source)
    print(f"{len(changed)} file(s) copied into {DEST}" + "".join(f"\n  {n}" for n in changed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
