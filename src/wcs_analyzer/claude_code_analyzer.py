"""Claude Code CLI-based analysis — uses the locally installed claude CLI."""

import json
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

from .analyzer import parse_segment_data
from .exceptions import AnalysisError
from .pricing import UsageTotals
from .prompts import DANCER_CONTEXT_TEMPLATE, PATTERN_VOCABULARY_INSTRUCTION, SYSTEM_PROMPT
from .scoring import SegmentAnalysis
from .video import extract_frames

logger = logging.getLogger(__name__)

# JSON schema for structured output from Claude Code
_ANALYSIS_SCHEMA = json.dumps({
    "type": "object",
    "properties": {
        "timing": {
            "type": "object",
            "properties": {
                "score": {"type": "number"},
                "on_beat": {"type": "boolean"},
                "off_beat_moments": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "timestamp_approx": {"type": "string"},
                            "description": {"type": "string"},
                            "beat_count": {"type": "string"},
                        },
                    },
                },
                "notes": {"type": "string"},
            },
            "required": ["score"],
        },
        "technique": {
            "type": "object",
            "properties": {
                "score": {"type": "number"},
                "posture": {"type": "object", "properties": {"score": {"type": "number"}, "notes": {"type": "string"}}},
                "extension": {"type": "object", "properties": {"score": {"type": "number"}, "notes": {"type": "string"}}},
                "footwork": {"type": "object", "properties": {"score": {"type": "number"}, "notes": {"type": "string"}}},
                "slot": {"type": "object", "properties": {"score": {"type": "number"}, "notes": {"type": "string"}}},
                "notes": {"type": "string"},
            },
            "required": ["score"],
        },
        "teamwork": {
            "type": "object",
            "properties": {"score": {"type": "number"}, "notes": {"type": "string"}},
            "required": ["score"],
        },
        "presentation": {
            "type": "object",
            "properties": {"score": {"type": "number"}, "notes": {"type": "string"}},
            "required": ["score"],
        },
        "patterns_identified": {"type": "array", "items": {"type": "string"}},
        "highlights": {"type": "array", "items": {"type": "string"}},
        "improvements": {"type": "array", "items": {"type": "string"}},
        "lead": {
            "type": "object",
            "properties": {
                "technique_score": {"type": "number"},
                "presentation_score": {"type": "number"},
                "notes": {"type": "string"},
            },
        },
        "follow": {
            "type": "object",
            "properties": {
                "technique_score": {"type": "number"},
                "presentation_score": {"type": "number"},
                "notes": {"type": "string"},
            },
        },
        "overall_impression": {"type": "string"},
    },
    "required": ["timing", "technique", "teamwork", "presentation"],
})


# CLI budget. Measured ~2.1 s per frame end-to-end on a 117-frame clip; the
# CLI reads every frame as a separate image, so a fixed 300 s / 25-turn cap
# fails on anything longer than about a minute at 2 fps.
_CLI_BASE_TIMEOUT_S = 300
_CLI_SECONDS_PER_FRAME = 4.5   # survey calls over ~330 frames have been taking 20+ min; 3.0 s/frame timed them out
_CLI_MIN_TURNS = 25
_CLI_FRAMES_PER_TURN = 5


def _cli_budget(n_frames: int) -> tuple[int, int]:
    """Return (timeout_seconds, max_turns) for a run over `n_frames` images."""
    timeout = int(_CLI_BASE_TIMEOUT_S + _CLI_SECONDS_PER_FRAME * n_frames)
    max_turns = max(_CLI_MIN_TURNS, n_frames // _CLI_FRAMES_PER_TURN + 10)
    return timeout, max_turns


def _check_claude_cli() -> str:
    """Check that the claude CLI is installed and return its path."""
    path = shutil.which("claude")
    if not path:
        raise AnalysisError(
            "Claude Code CLI not found. Install it from https://claude.ai/code "
            "or use --provider gemini instead."
        )
    return path


def analyze_dance_claude_code(
    video_path: Path,
    detail: str = "medium",
    dancers: str | None = None,
    fps: float = 3.0,
    max_dimension: int = 768,
    model: str | None = None,
) -> list[SegmentAnalysis]:
    """Analyze a dance video using the Claude Code CLI.

    Extracts frames, saves them as images, then invokes the claude CLI
    to read and analyze them. No separate API key needed — uses the
    user's existing Claude Code authentication.

    Args:
        video_path: Path to the video file.
        detail: Analysis detail level (low/medium/high).
        dancers: Optional description of which dancers to focus on.
        fps: Accepted for interface parity with the Claude API provider.
            The actual sampling rate is derived from `detail` (see
            `detail_fps` below), so this value is not used.
        max_dimension: Max width/height in pixels for extracted frames.
            768 is the token-efficient default; 1080 (`--hd`) gives the
            model more detail at higher cost.
        model: Model id passed to the CLI via --model. None leaves the
            choice to the user's Claude Code default, which may be a far
            more expensive model than the one the report labels.

    Returns:
        List containing a single SegmentAnalysis.
    """
    claude_path = _check_claude_cli()

    # FPS per detail level — controls how many frames get analyzed.
    # Higher rates cost more but catch fast WCS footwork; HD pulls 4fps.
    detail_fps = {"low": 1.0, "medium": 2.0, "high": 4.0}
    analysis_fps = detail_fps.get(detail, 2.0)

    # Extract frames at the analysis FPS directly
    logger.info("Extracting frames at %.1f fps for Claude Code analysis...", analysis_fps)
    frames = extract_frames(video_path, fps=analysis_fps, max_dimension=max_dimension)

    if not frames.images:
        raise AnalysisError("No frames extracted from video")

    selected = frames.images
    logger.info("Extracted %d frames (%.0fs video at %.1f fps)", len(selected), frames.duration, analysis_fps)

    # Save frames to temp directory
    with tempfile.TemporaryDirectory(prefix="wcs_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        frame_paths = []
        for i, img_b64 in enumerate(selected):
            import base64
            frame_file = tmp_path / f"frame_{i:03d}.jpg"
            frame_file.write_bytes(base64.b64decode(img_b64))
            frame_paths.append(str(frame_file))

        # Build the prompt
        dancer_context = ""
        if dancers:
            dancer_context = DANCER_CONTEXT_TEMPLATE.format(dancer_description=dancers) + "\n\n"

        # Annotate every frame with its timestamp so the model can cite
        # moments in seconds instead of opaque frame numbers.
        frame_list = "\n".join(
            f"- {p}  (t={ts:.2f}s)" for p, ts in zip(frame_paths, frames.timestamps)
        )
        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"{dancer_context}"
            f"Analyze these {len(frame_paths)} sequential frames from a West Coast Swing dance video "
            f"({frames.duration:.0f}s total, sampled at {analysis_fps:g} fps, so consecutive "
            f"frames are {1 / analysis_fps:.2f}s apart).\n\n"
            f"Read each of these image files and analyze the dance. Each frame is listed with "
            f"its timestamp; when you cite a moment, use the timestamp in seconds:\n{frame_list}\n\n"
            f"After viewing all frames, provide your WSDC-style scoring analysis as JSON.\n\n"
            f"For `pattern_timeline`, walk through the clip chronologically and give contiguous "
            f"time windows (start_time/end_time in seconds) naming the pattern(s) in each window. "
            f"Keep `patterns_identified` to plain pattern names with no timestamps or notes; put "
            f"timestamps only in `pattern_timeline`, `off_beat_moments`, `highlights` and notes. "
            f"{PATTERN_VOCABULARY_INSTRUCTION}\n\n"
            f"You MUST respond with ONLY valid JSON in this exact format:\n"
            f'{{"timing": {{"score": <1-10>, "off_beat_moments": [], "notes": "..."}}, '
            f'"technique": {{"score": <1-10>, "posture": {{"score": <1-10>, "notes": "..."}}, '
            f'"extension": {{"score": <1-10>, "notes": "..."}}, "footwork": {{"score": <1-10>, "notes": "..."}}, '
            f'"slot": {{"score": <1-10>, "notes": "..."}}, "notes": "..."}}, '
            f'"teamwork": {{"score": <1-10>, "notes": "..."}}, '
            f'"presentation": {{"score": <1-10>, "notes": "..."}}, '
            f'"patterns_identified": ["<pattern name only>"], '
            f'"pattern_timeline": [{{"start_time": <seconds>, "end_time": <seconds>, '
            f'"patterns": ["<pattern name>"], "quality": "<strong|solid|needs_work|weak>", '
            f'"timing": "<on_beat|slightly_off|off_beat>", "notes": "..."}}], '
            f'"highlights": ["..."], "improvements": ["..."], '
            f'"lead": {{"technique_score": <1-10>, "presentation_score": <1-10>, "notes": "..."}}, '
            f'"follow": {{"technique_score": <1-10>, "presentation_score": <1-10>, "notes": "..."}}, '
            f'"overall_impression": "..."}}\n\n'
            f"Only output valid JSON, no other text."
        )

        # Call claude CLI with a time/turn budget sized to the frame count
        timeout, max_turns = _cli_budget(len(frame_paths))
        logger.info(
            "Invoking Claude Code CLI (%d frames, timeout %ds, max %d turns)...",
            len(frame_paths), timeout, max_turns,
        )
        result, usage = _call_claude_cli(
            claude_path, prompt, timeout=timeout, max_turns=max_turns, model=model,
        )

    return [_parse_response(result, frames.duration, usage)]


def _call_claude_cli(
    claude_path: str, prompt: str, timeout: int = 300, max_turns: int = _CLI_MIN_TURNS,
    model: str | None = None,
) -> tuple[dict, UsageTotals]:
    """Call the claude CLI and return (parsed JSON, usage)."""
    cmd = [
        claude_path,
        "-p", prompt,
        "--output-format", "json",
        "--allowedTools", "Read",
        "--max-turns", str(max_turns),
    ]
    if model:
        cmd += ["--model", model]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise AnalysisError(
            f"Claude Code CLI timed out after {timeout}s. "
            "Try --detail low for fewer frames, or trim the clip."
        )
    except FileNotFoundError:
        raise AnalysisError("Claude Code CLI not found")

    # Parse the outer JSON from claude --output-format json. Older CLIs print
    # one envelope dict; Claude Code 2.x prints a list of stream events.
    try:
        parsed = json.loads(proc.stdout) if proc.stdout else {}
    except json.JSONDecodeError:
        parsed = {}
    envelope = _result_envelope(parsed)

    # Check for errors in the envelope or return code
    if envelope.get("is_error") or proc.returncode != 0:
        raise AnalysisError(f"Claude Code CLI failed: {_cli_error_detail(envelope, proc)}")

    usage = _usage_from_envelope(envelope)

    # The structured output is in the "result" field
    result_text = envelope.get("result", "")

    # Try to parse the result as JSON directly (from --json-schema)
    if isinstance(result_text, dict):
        return result_text, usage

    # Sometimes it comes back as a JSON string
    try:
        return json.loads(result_text), usage  # type: ignore[no-any-return]
    except (json.JSONDecodeError, TypeError):
        pass

    # Try to extract JSON from markdown fences
    text = str(result_text).strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
    if text.endswith("```"):
        text = text[:-3]
    try:
        return json.loads(text.strip()), usage  # type: ignore[no-any-return]
    except json.JSONDecodeError:
        pass

    # Last resort: Claude sometimes emits prose, then a fenced JSON block,
    # then more prose. Scan for the first valid JSON object by locating a
    # ```json fence, and if that fails, the first { and balanced }.
    parsed = _extract_json_from_prose(str(result_text))
    if parsed is not None:
        return parsed, usage
    raise AnalysisError(f"Could not parse analysis result: {str(result_text)[:300]}")


def _cli_error_detail(envelope: dict, proc: "subprocess.CompletedProcess[str]") -> str:
    """Best available description of a failed CLI call.

    The CLI does not always put its reason in ``result``: an aborted run may
    carry only a ``subtype`` (``error_max_turns``, ``error_during_execution``)
    or an ``errors`` list, and a crash may leave nothing but the exit code.
    """
    parts: list[str] = []
    result = envelope.get("result")
    if isinstance(result, str) and result.strip():
        parts.append(result.strip()[:500])
    subtype = envelope.get("subtype")
    if subtype and subtype != "success":
        parts.append(f"subtype={subtype}")
    errors = envelope.get("errors")
    if errors:
        parts.append("errors=" + "; ".join(str(e) for e in errors)[:500])
    stderr = (proc.stderr or "").strip()
    if stderr:
        parts.append(stderr[-500:])
    if not parts:
        tail = (proc.stdout or "").strip()[-300:]
        parts.append(f"exit code {proc.returncode}" + (f", stdout tail: {tail}" if tail else ", no output"))
    return " | ".join(parts)


def _result_envelope(parsed: object) -> dict:
    """Normalise `claude --output-format json` output to a single result dict.

    Older CLIs emit one envelope dict. Claude Code 2.x emits a list of
    events (system/init, assistant, rate_limit_event, result); the final
    text, `is_error`, `usage`, and `total_cost_usd` live on the item whose
    type is "result". Newer CLIs no longer put `model` on that item, so it
    is recovered from `modelUsage` (keyed by model id) or the init event.
    """
    if isinstance(parsed, dict):
        return parsed
    if not isinstance(parsed, list):
        return {}
    events = [item for item in parsed if isinstance(item, dict)]
    result = next((e for e in reversed(events) if e.get("type") == "result"), None)
    if result is None:
        return events[-1] if events else {}
    envelope = dict(result)
    if not envelope.get("model"):
        by_model = envelope.get("modelUsage") or {}
        init = next((e for e in events if e.get("type") == "system"), {})
        envelope["model"] = next(iter(by_model), None) or init.get("model", "")
    return envelope


def _extract_json_from_prose(text: str) -> dict | None:
    """Pull a JSON object out of a prose+JSON response.

    Claude Code CLI sometimes prefixes its JSON with explanatory prose,
    wraps it in a ```json fence, or appends more prose after. Try three
    strategies in order, returning the first one that parses.
    """
    # 1. Look for a ```json (or bare ```) fence anywhere in the text
    for marker in ("```json", "```"):
        start = text.find(marker)
        if start == -1:
            continue
        content_start = start + len(marker)
        end = text.find("```", content_start)
        if end == -1:
            continue
        candidate = text[content_start:end].strip()
        try:
            result = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(result, dict):
            return result

    # 2. Scan for the first top-level { and match its closing }.
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escape = False
        for i in range(start, len(text)):
            c = text[i]
            if escape:
                escape = False
                continue
            if c == "\\":
                escape = True
                continue
            if c == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:i + 1]
                    try:
                        result = json.loads(candidate)
                    except json.JSONDecodeError:
                        break
                    if isinstance(result, dict):
                        return result
                    break
        start = text.find("{", start + 1)
    return None


def _usage_from_envelope(envelope: dict) -> UsageTotals:
    """Extract token counts and total cost from the claude CLI envelope.

    The CLI reports `total_cost_usd` directly (authoritative, matches
    actual billing), so we prefer that over re-estimating from our own
    price table. Falls back to token-based estimation if the envelope
    doesn't include a cost.
    """
    usage_block = envelope.get("usage") or {}
    input_tokens = int(usage_block.get("input_tokens", 0) or 0)
    output_tokens = int(usage_block.get("output_tokens", 0) or 0)
    model = envelope.get("model", "") or ""

    cost = envelope.get("total_cost_usd")
    if isinstance(cost, (int, float)) and cost >= 0:
        return UsageTotals(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost=round(float(cost), 4),
            model=model or "claude-code",
            pricing_known=True,
        )
    return UsageTotals.from_counts(model or "claude-sonnet-4-6", input_tokens, output_tokens)


def _parse_response(data: dict, duration: float, usage: UsageTotals | None = None) -> SegmentAnalysis:
    """Convert parsed JSON dict into a SegmentAnalysis (whole-video summary)."""
    seg = parse_segment_data(data, start_time=0.0, end_time=duration, usage=usage)
    seg.is_summary = True
    return seg
