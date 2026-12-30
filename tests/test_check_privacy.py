"""Tests for tools/check_privacy.py. Offending strings are assembled so this file passes the check."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "check_privacy.py"
spec = importlib.util.spec_from_file_location("check_privacy", SCRIPT)
assert spec is not None and spec.loader is not None
cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)

B = "b" + "ib"


@pytest.mark.parametrize("text", [
    f"lead wearing {B} 999", f"2024-01-fest-finals-{B}999_1.MOV", f"fest_{B}999", f'dict({B}="999")',
    f"{B.title()} #999", f"{B} number 999",
    "/Us" + "ers/someone/clip", "/ho" + "me/someone/clip", "C:\\Us" + "ers\\someone",
    "sk-" + "ant-" + "a1" * 15, "AI" + "za" + "b2" * 17,
])
def test_personal_data_is_flagged(text: str):
    assert [n for n, _ in cp.check_text("fine\n" + text, [])] == [2]


@pytest.mark.parametrize("text", [
    "lead wearing bib 42", "examplefest-finals-bib43_1.MOV", "the user's bib; shown on the card", "bibliography 1999",
    'export ANTHROPIC_API_KEY="sk-ant-..."', "~/.wcs-analyzer/cache", "/home/runner/work",
])
def test_examples_pass(text: str):
    assert cp.check_text(text, []) == []


@pytest.mark.parametrize("name,bad", [
    ("bench/progress.json", True), ("videos.csv", True), ("videos.csv.bak-1", True), ("clip.MOV", True),
    ("clip_coach/coach_report.html", True), ("a/coach_song/strips/n.png", True),
    ("src/wcs_analyzer/coach.py", False), ("src/wcs_analyzer/video.py", False), (".claude/skills/wcs-coach/SKILL.md", False),
])
def test_data_files(name: str, bad: bool, tmp_path: Path):
    assert bool(cp.check_file(tmp_path / "absent", name, [])) is bad


def test_private_terms_are_checked_without_being_printed(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    terms = tmp_path / "terms"
    terms.write_text("# events\nSecret Swing\n\nAnn\n")
    note = tmp_path / "note.md"
    note.write_text("ok\nat the secret swing final\nannotated is a different word\nclip_ann_1\n")
    assert cp.main([str(note), "--terms", str(terms)]) == 1
    out = capsys.readouterr().out
    assert "note.md:2:" in out and "note.md:3" not in out and "note.md:4:" in out
    assert "secret swing" not in out.lower()


def test_the_repo_is_clean(tmp_path: Path):
    assert cp.main(["--terms", str(tmp_path / "none")]) == 0
