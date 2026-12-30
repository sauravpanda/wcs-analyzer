"""Tests for the season tools: events from the manifest, per-song metrics, dashboard build."""
import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "season"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


pd = _load("progress_data")


def _report(video: str, *, focus: float = 0.9, keep: int = 2, refine: int = 3, strict: bool = True,
            first_note: float = 3.0, duration: float = 100.0) -> dict:
    notes = [{"time": first_note, "end_time": first_note + 5.0, "kind": "refine", "counts": "before count 1",
              "note": "You are standing before the dance starts and the slot never forms.", "tags": ["count1"]}]
    # every other note follows the first one, so a late first note means the opening was never seen
    notes += [{"time": first_note + 17.0 + i * 10, "end_time": None, "kind": "refine", "counts": "",
               "note": "The anchor is skipped and the hand rides overhead."} for i in range(refine - 1)]
    notes += [{"time": first_note + 12.0 + i * 10, "end_time": None, "kind": "keep", "counts": "", "note": "Clean turn on time."}
              for i in range(keep)]
    # grooving through the intro is not dead time, and a closed position on the drop is a choice, not a stall
    notes += [{"time": first_note + 1.0, "end_time": first_note + 6.0, "kind": "refine", "counts": "before count 1",
               "note": "You are standing in a loose closed hold marking time with small weight shifts through the intro.",
               "tags": ["pulse"]},
              {"time": 70.0, "end_time": 74.0, "kind": "refine", "counts": "",
               "note": "You close chest-to-chest on the energy drop and hold it for four counts: a deliberate stop, but exit on the next 1.",
               "tags": ["phrasing"]}]
    r = {
        "video_name": video, "duration": duration, "model": "claude-opus-5",
        "focus": {"identified": True, "description": "lead in white shirt, bib 42", "confidence": focus, "occluded": []},
        "doing_well": ["Calm partnership."], "work_on": "Drive count 1.", "summary": "A warm dance with no slot.",
        "themes": [{"title": "The slot keeps collapsing", "detail": "Count 1 steps in.", "examples": [20.0]}],
        "notes": notes,
        "phrases": [{"time": 10.0, "acknowledged": True, "how": "hit"}, {"time": 26.0, "acknowledged": False, "how": "none"},
                    {"time": 42.0, "acknowledged": None, "how": "not judged"}],
        "zooms": [{"time": 20.0, "reason": "no anchor", "count_notes": [{"time": 20.1, "count": "5", "observation": "late"}],
                   "diagnosis": "The anchor is cut short.", "fix": "Tape a lane and anchor in it.", "confidence": 0.6,
                   "visibility": "clear", "kind": "refine", "strip": "zoom_00.jpg",
                   "count1": "falls back", "rhythm": "straight", "tags": ["anchor", "count1"]}],
        "patterns": ["sugar push", "whip"],
        "music": {"bpm": 100.0, "music_start": 1.0, "phrase_starts": [10.0, 26.0, 42.0],
                  "method": "structure-v2+judge" if strict else "structure-v2", "feel": "swung", "swing_ratio": 0.64},
        "movement": {"count1": "falls back", "rhythm": "straight on a swung song", "body": "Torso held still."},
        "usage": {"input_tokens": 1, "output_tokens": 1, "estimated_cost": 2.5},
        "warnings": [],
    }
    if strict:
        r["phrase_decoys"] = [{"time": 18.0, "acknowledged": False}, {"time": 34.0, "acknowledged": True}]
        r["phrase_judge_calibration"] = {"real": 2, "real_hit": 1, "decoys": 2, "decoys_hit": 1}
    return r


def _season(tmp_path: Path) -> tuple[Path, Path]:
    rows = [
        # a multi-word event name with no `short`: label comes from initials
        dict(file="2024-03-swing-by-the-lake-newcomer-finals-bib42_1.MOV", event="Swing by the Lake 2024", comp_date="2024-03-17",
             division="newcomer", comp_mode="j&j", comp_stage="finals", bib="42", role="lead", dancers_hint="lead wearing bib 42",
             result="5th of 12; prelim Y N Y N Y", judge_rank_hint="1", notes="", short="", marks=""),
        dict(file="2024-03-swing-by-the-lake-newcomer-finals-bib42_2.MOV", event="Swing by the Lake 2024", comp_date="2024-03-17",
             division="newcomer", comp_mode="j&j", comp_stage="finals", bib="42", role="lead", dancers_hint="lead wearing bib 42",
             result="5th of 12; prelim Y N Y N Y", judge_rank_hint="1", notes="", short="", marks=""),
        # the same event, a different contest, with an explicit short label
        dict(file="2024-03-swing-by-the-lake-strictly-prelims-bib42_1.MOV", event="Swing by the Lake 2024", comp_date="2024-03-17",
             division="novice", comp_mode="strictly", comp_stage="prelims", bib="42", role="lead", dancers_hint="lead wearing bib 42",
             result="DNQ", judge_rank_hint="2", notes="", short="Lake Str", marks="Y N N"),
        # an earlier-dated event listed later in the file: ordering must come from the date
        dict(file="2024-01-examplefest-novice-prelims-bib43_1.MP4", event="Examplefest 2024", comp_date="2024-01-20",
             division="novice", comp_mode="j&j", comp_stage="prelims", bib="43", role="lead", dancers_hint="lead wearing bib 43",
             result="Advanced", judge_rank_hint="3", notes="", short="", marks=""),
    ]
    manifest = tmp_path / "videos.csv"
    with manifest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    bench = tmp_path / "bench"
    reports = {
        "2024-03-swing-by-the-lake-newcomer-finals-bib42_1": _report(rows[0]["file"], keep=3, refine=3),
        "2024-03-swing-by-the-lake-newcomer-finals-bib42_2": _report(rows[1]["file"], focus=0.2),          # excluded
        "2024-03-swing-by-the-lake-strictly-prelims-bib42_1": _report(rows[2]["file"], strict=False),
        "2024-01-examplefest-novice-prelims-bib43_1": _report(rows[3]["file"], first_note=60.0),           # partial coverage
        "old-clip-not-in-manifest": _report("old-clip-not-in-manifest.MOV"),
    }
    for stem, r in reports.items():
        d = bench / f"coach_{stem}"
        d.mkdir(parents=True)
        (d / "coach.json").write_text(json.dumps(r))
    (bench / "plan.json").write_text(json.dumps([{"id": "x", "title": "Custom item", "metric": None, "why": "w", "drills": ["d"]}]))
    return manifest, bench


def test_events_come_from_the_manifest(tmp_path: Path):
    manifest, bench = _season(tmp_path)
    out = pd.build(manifest, bench, bench / "plan.json")

    # date, then stage order; the event with two contests gets a stage suffix on its auto label
    assert [e["short"] for e in out["events"]] == ["Examplefest", "Lake Str", "SBTL F"]
    lake = out["events"][2]
    assert lake["label"] == "Swing by the Lake 2024" and lake["round"] == "Final" and lake["division"] == "Newcomer"
    assert lake["result_short"] == "5th of 12" and lake["bib"] == "42"
    assert lake["n_clips"] == 2 and lake["n_used"] == 1            # the 20%-focus song is kept but not averaged
    assert lake["keep_share"] == 0.375                                # 3 keep of 8 notes on the used song
    assert lake["decoys"] == 2 and lake["decoy_hits"] == 1 and lake["decoy_rate"] == 0.5
    assert lake["phrase_rate"] == 0.5 and lake["phrases"] == 2      # the null verdict is not judged
    strictly = out["events"][1]
    assert strictly["marks"] == "Y N N" and strictly["decoys"] == 0
    assert out["pairs"] == []                                          # the final and the prelim are different contests
    assert out["skipped"] == ["coach_old-clip-not-in-manifest"]
    assert out["plan"][0]["title"] == "Custom item"
    assert out["chance_level"] == {"decoys": 2, "hits": 1, "rate": 0.5}   # pooled over the season's used songs
    # quality-of-movement tallies, pooled over the used songs' slow-motion looks
    assert lake["count1_obs"] == 1 and lake["count1_fallback"] == 1 and lake["count1_rate"] == 1.0
    assert lake["rhythm_obs"] == 1 and lake["rhythm_mismatch"] == 1 and lake["feels"] == {"swung": 1}
    assert {"count1", "rhythm", "body", "free_arm", "pulse"} <= {f["id"] for f in out["families"]}


def test_rounds_pair_prelim_with_final_of_the_same_contest():
    def event(label: str, mode: str, stage: str, division: str = "Novice", n_used: int = 1) -> dict:
        return dict(key=pd.slug(f"{label}-{mode}-{stage}"), label=label, mode=mode, stage=stage, division=division, n_used=n_used)

    events = [
        event("Examplefest", "j&j", "Prelims"), event("Examplefest", "j&j", "semis"), event("Examplefest", "j&j", "finals"),
        event("Examplefest", "strictly", "finals"),                                          # no prelim on camera
        event("Lake", "j&j", "prelims"), event("Lake", "j&j", "finals", division="Open"),    # different contests
        event("Hill", "j&j", "prelims"), event("Hill", "j&j", "finals", n_used=0),           # nothing usable to compare
    ]
    assert pd.round_pairs(events) == [["examplefest-j-j-prelims", "examplefest-j-j-finals"]]


def test_song_metrics_and_exclusions(tmp_path: Path):
    manifest, bench = _season(tmp_path)
    out = pd.build(manifest, bench, None)
    by_id = {c["id"]: c for c in out["clips"]}
    used = by_id["2024-03-swing-by-the-lake-newcomer-finals-bib42_1"]
    assert used["used"] and used["clip"] == 1 and used["phrase_judge"] == "strict"
    assert used["opening_s"] == 5.0 and used["families"]["anchor"] == 2 and used["families"]["slot"] == 1
    assert used["stall_s"] == 5.0                                        # "standing" note counts; the deliberate stop does not
    assert used["opening_s"] == 5.0                                      # the groove note at 1 s is not dead time
    assert used["families"]["closed"] == 1                               # the chosen stop is not a closed-family note
    assert used["families"]["count1"] == 1                               # counted from the note's tag, not its words
    assert used["feel"] == "swung" and used["swing_ratio"] == 0.64
    assert used["count1"] == "falls back" and used["rhythm"] == "straight on a swung song"
    assert used["count1_fallback"] == 1 and used["count1_obs"] == 1 and used["rhythm_mismatch"] == 1
    assert next(m for m in used["moments"] if m["t"] == 3.0)["tags"] == ["count1"]
    assert by_id["2024-03-swing-by-the-lake-newcomer-finals-bib42_2"]["exclude_reason"] == "couple not confirmed on camera"
    partial = by_id["2024-01-examplefest-novice-prelims-bib43_1"]
    assert partial["partial"] and not partial["used"] and "60s" in partial["exclude_reason"]
    assert by_id["2024-03-swing-by-the-lake-strictly-prelims-bib42_1"]["phrase_judge"] == "in-run"
    assert len(out["drills"]) == 4 and out["drills"][0]["family"] == "anchor"
    assert "plan" not in out


def test_build_writes_hosted_and_local_pages(tmp_path: Path):
    manifest, bench = _season(tmp_path)
    (bench / "progress.json").write_text(json.dumps(pd.build(manifest, bench, None)))
    (bench / "proxies").mkdir()
    (bench / "proxies" / "2024-03-swing-by-the-lake-newcomer-finals-bib42_1.mp4").write_bytes(b"x")
    res = subprocess.run([sys.executable, str(TOOLS / "build_progress.py"), "--bench", str(bench)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    hosted = (bench / "progress_dashboard.html").read_text()
    local = (bench / "progress_dashboard_local.html").read_text()
    assert "__DATA_JSON__" not in hosted and "const LOCAL_BASE = null" in hosted
    assert local.startswith("<!doctype html>") and (bench / "proxies").as_uri() in local
    assert "3 songs have no .mp4" in res.stdout
    assert "DATA.pairs" in hosted
