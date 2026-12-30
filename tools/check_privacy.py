"""Fail when tracked files carry personal data: bibs, home paths, keys, footage or reports.

Competition footage and its results identify people, so the repo only uses made-up events
and the example bibs below. This checks every file git tracks (or the paths given):

  python tools/check_privacy.py                 # tracked files; CI runs this
  python tools/check_privacy.py pr_body.md      # any text you are about to post

Names, events and partners cannot be recognised generically. Put them in `.privacy-terms`
at the repo root (gitignored, one per line, `#` for comments) and they are checked locally
too. Findings never print the matched text, so a CI log cannot repeat a leak.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TERMS_FILE = ".privacy-terms"
EXAMPLE_BIBS = {"42", "43"}

BIB = re.compile(r"(?<![a-z])bib(?:\s+number)?[\s_:=#\"'-]*(\d{1,4})(?!\d)", re.I)
TEXT_RULES = [
    ("home folder path", re.compile(r"(?:/Users|/home|[A-Z]:\\+Users)[/\\]+(?!runner\b)[A-Za-z0-9]")),
    ("API key or token", re.compile(r"sk-ant-[\w-]{20,}|AIza[\w-]{30,}|\bgh[opsu]_\w{30,}|\bgithub_pat_\w{30,}")),
]
DATA_FILES = re.compile(
    r"(?:^|/)(?:bench|proxies|[^/]*_coach|coach_[^/]*)/"
    r"|(?:^|/)(?:videos[^/]*\.csv[^/]*|coach\.json[^/]*|progress\.json|phrase_map\.json|song_map\.svg)$"
    r"|\.(?:mp4|mov|avi|mkv|webm|wmv|flv|m4a|mp3|wav|heic|jpe?g)$", re.I)


def load_terms(path: Path) -> list[re.Pattern[str]]:
    if not path.exists():
        return []
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [re.compile(rf"(?<![^\W_]){re.escape(t)}(?![^\W_])", re.I) for t in lines if t and not t.startswith("#")]


def has_real_bib(text: str) -> bool:
    return any(m.group(1) not in EXAMPLE_BIBS for m in BIB.finditer(text))


def check_text(text: str, terms: list[re.Pattern[str]]) -> list[tuple[int, str]]:
    """(line number, rule) for every problem in the text."""
    found = []
    for i, line in enumerate(text.splitlines(), 1):
        if has_real_bib(line):
            found.append((i, f"bib number other than the examples ({', '.join(sorted(EXAMPLE_BIBS))})"))
        found += [(i, name) for name, rule in TEXT_RULES if rule.search(line)]
        if any(t.search(line) for t in terms):
            found.append((i, f"term listed in {TERMS_FILE}"))
    return found


def tracked_files(root: Path) -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def check_file(path: Path, name: str, terms: list[re.Pattern[str]]) -> list[str]:
    problems = []
    if DATA_FILES.search(name):
        problems.append(f"{name}: footage, report or manifest file")
    if has_real_bib(name) or any(t.search(name) for t in terms):
        problems.append(f"{name}: personal data in the file name")
    if not path.is_file():   # deleted in the working tree but not committed yet
        return problems
    data = path.read_bytes()
    if b"\0" in data:        # binary
        return problems
    return problems + [f"{name}:{n}: {rule}" for n, rule in check_text(data.decode("utf-8", "replace"), terms)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", type=Path, help="files to check (default: everything git tracks)")
    ap.add_argument("--terms", type=Path, default=ROOT / TERMS_FILE, help=f"private terms (default: {TERMS_FILE})")
    args = ap.parse_args(argv)
    terms = load_terms(args.terms)
    if args.paths:
        missing = [str(p) for p in args.paths if not p.is_file()]
        if missing:
            ap.error(f"not a file: {', '.join(missing)}")
        files = [(p, p.name) for p in args.paths]
    else:
        files = [(ROOT / n, n) for n in tracked_files(ROOT)]
    problems = [msg for path, name in files for msg in check_file(path, name, terms)]
    for msg in problems:
        print(msg)
    print(f"{len(files)} files checked, {len(terms)} private terms, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
