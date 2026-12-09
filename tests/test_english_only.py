"""Everything published is in English: no Spanish text in src/, tests/, docs/, dev/, the README or CI files.

The check looks for Spanish-only characters (¿ ¡ ñ) and common Spanish words. Lines that must keep Spanish data
values (read from lab files, not text) are listed in ``ALLOWED`` by file and a substring of the line.
"""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCOPES = ("src", "tests", "docs", "dev", "examples", ".github", "README.md", "CITATION.cff", "Run.py", "Run.bat", "pyproject.toml")
SUFFIXES = {".py", ".ipynb", ".md", ".yml", ".yaml", ".toml", ".cff", ".bat", ".ps1", ".txt", ".json", ".csv", ""}
CHARACTERS = re.compile(r"[¿¡ñÑ]")
# Words that are Spanish and not English (accented forms of common words included).
WORDS = re.compile(
    r"\b(el|los|las|una|unos|del|para|por|con|sin|pero|porque|cuando|donde|desde|hasta|entre|sobre|tambi[eé]n|"
    r"est[aá]|est[aá]n|esta|este|estos|es|son|fue|ser|hay|muy|m[aá]s|menos|se|que|qu[eé]|como|c[oó]mo|"
    r"latido|latidos|fase|se[nñ]al|archivo|carpeta|resultados|revisar|s[ií]|integrar|invierte|"
    r"[aá]nimo|aqu[ií]|ahora|hacer|tiene|puede|debe|todos|todas|cada|otro|otra|nuevo|nueva|"
    r"ventana|grabaci[oó]n|canal|canales|frecuencia|actividad|espont[aá]nea)\b",
    re.IGNORECASE)
# English words caught by the list above; they are not counted.
ENGLISH = {"es", "se", "con", "son", "canal", "sin", "el", "para", "est"}  # also codes: se = standard error, el = element
ALLOWED = {
    # data values read from review files, not text
    "dev/validation/p3_gate.py": ('"si"', '"revisar"', "'si'"),
    "dev/sessions/2026-12-08_p3_study_mode.md": ("si/no/revisar→yes/no/review",),
    # this file names what it looks for
    "tests/test_english_only.py": ("",),
}
MIN_WORDS = 2  # a line counts as Spanish with two Spanish words (one may be a name or a code)


def tracked_files():
    out = subprocess.run(["git", "ls-files", "--", *SCOPES], cwd=ROOT, capture_output=True, text=True, check=True)
    for name in out.stdout.splitlines():
        path = ROOT / name
        if path.suffix.casefold() in SUFFIXES and path.is_file():
            yield name, path


def spanish_lines(text: str):
    for number, line in enumerate(text.splitlines(), 1):
        words = [w for w in WORDS.findall(line) if w.casefold() not in ENGLISH]
        if CHARACTERS.search(line) or len(words) >= MIN_WORDS:
            yield number, line.strip()


def test_spanish_detector():
    assert list(spanish_lines("# la fase se invierte en el latido 4"))
    assert list(spanish_lines("¿Qué?"))
    assert not list(spanish_lines("# the phase inverts at beat 4 (es: Spanish code, con: constant)"))


def test_no_spanish_text():
    found = []
    for name, path in tracked_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        allowed = ALLOWED.get(name, ())
        for number, line in spanish_lines(text):
            if any(a in line for a in allowed):
                continue
            found.append(f"{name}:{number}: {line[:120]}")
    assert not found, "Spanish text (everything published must be in English):\n" + "\n".join(found)
