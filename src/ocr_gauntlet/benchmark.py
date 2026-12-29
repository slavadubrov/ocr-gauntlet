"""Run OCR engines on the pages of a manifest and print one summary row per engine."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from ocr_gauntlet import engines
from ocr_gauntlet.metrics import (
    NORMALIZATION,
    field_metrics,
    reading_order_accuracy,
    table_metrics,
    text_metrics,
)
from ocr_gauntlet.utils import load_manifest, load_sample, sha256

ENGINE_NAMES = (
    "tesseract",
    "paddle",
    "docling-tesseract",
    "docling-easyocr",
    "docling-granite",
    "dots-ocr",
    "mistral",
    "gemini",
)
REMOTE = {"gemini", "mistral", "dots-ocr"}
DEFAULT_MODELS = {
    "gemini": engines.GEMINI_MODEL,
    "mistral": engines.MISTRAL_MODEL,
    "paddle": engines.PADDLE_MODEL,
    "dots-ocr": engines.DOTS_MODEL,
    "docling-granite": engines.GRANITE_MODEL,
}
NOT_INSTALLED = "dependency/input unavailable"
NOT_ALLOWED = "remote execution not enabled"

# (engine name, sample, settings) -> (text, metadata)
Runner = Callable[[str, dict, dict], tuple[str, dict]]


def _run(name: str, sample: dict, settings: dict) -> tuple[str, dict]:
    image = load_sample(sample)  # also refuses a file with more than one page
    if name.startswith("docling-"):
        return engines.run_docling(
            sample["image"],
            ocr_backend="easyocr" if name.endswith("easyocr") else "tesseract",
            use_vlm=name.endswith("granite"),
            **settings,
        )
    adapters = {
        "tesseract": engines.run_tesseract,
        "paddle": engines.run_paddle,
        "gemini": engines.run_gemini,
        "mistral": engines.run_mistral_ocr,
        "dots-ocr": engines.run_dots_ocr,
    }
    return adapters[name](image, **settings)


def score_output(text: str, meta: dict, sample: dict) -> dict:
    target = sample["target"]
    out = {"metrics": {}, "evaluation_status": "not_scored", "evaluation_reason": None}
    if meta["status"] != "success":
        out["evaluation_reason"] = "extraction did not complete"
        return out
    if not sample["reviewed"]:
        out["evaluation_reason"] = "reference not reviewed"
        return out
    if meta.get("output_format") == target.get("output_format", "text"):
        out["metrics"].update(text_metrics(text, target["text"]))
        out["evaluation_status"] = "scored"
    else:
        out["evaluation_reason"] = (
            "output/reference formats differ; raw output retained for structural evaluation"
        )
    # Structured predictions are explicit, never inferred from gold or string containment.
    for key, scorer in (("fields", field_metrics), ("table", table_metrics)):
        if key in target:
            if key in meta:
                out["metrics"].update(scorer(meta[key], target[key]))
            else:
                out[f"{key}_status"] = "unsupported"
    if "reading_order" in target:
        if "reading_order" in meta:
            out["metrics"]["reading_order_accuracy"] = reading_order_accuracy(
                meta["reading_order"], target["reading_order"]
            )
        else:
            out["reading_order_status"] = "unsupported"
    return out


def check_selection(names: list[str], settings: dict, known: tuple[str, ...]) -> None:
    if not names or len(set(names)) != len(names) or set(names) - set(known):
        raise ValueError(f"Select unique engines from {known}")
    if set(settings) - set(names):
        raise ValueError("Settings provided for an unselected engine")
    # Secrets belong in env; do not serialize caller-supplied credentials.
    if any(
        "key" in key.lower() or "token" in key.lower()
        for config in settings.values()
        for key in config
    ):
        raise ValueError(
            "Pass credentials through environment variables, not benchmark settings"
        )


def git_state() -> tuple[str | None, bool | None]:
    """The commit of the working folder, and whether it has uncommitted changes."""
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        changes = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return head.strip(), bool(changes.strip())


def run_identity(manifest: Path) -> dict:
    """What is the same in every row of one run."""
    head, dirty = git_state()
    code = b"".join(
        path.name.encode() + path.read_bytes()
        for path in sorted(Path(__file__).parent.glob("*.py"))
    )
    return {
        "schema_version": 1,
        "run_id": str(uuid.uuid4()),
        "manifest_sha256": sha256(manifest),
        "normalization": NORMALIZATION,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_head": head,
        "git_dirty": dirty,
        "implementation_sha256": hashlib.sha256(code).hexdigest(),
    }


def plan_row(name: str, sample: dict, settings: dict, identity: dict) -> dict:
    """The row of a page that no engine has read. It stays like this if it is skipped."""
    return {
        **identity,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "engine": name,
        "model_requested": settings.get("model", DEFAULT_MODELS.get(name)),
        "document": sample["id"],
        "input_sha256": sample["image_sha256"],
        "reference_sha256": sample["reference_sha256"],
        "provenance": {
            key: value
            for key, value in sample.items()
            if key not in {"target", "image", "reference"}
        },
        "requested_settings": settings,
        "status": "skipped",
        "reason": NOT_ALLOWED,
        "text": "",
        "cost_usd": None,
        "metrics": {},
        "evaluation_status": "not_scored",
        "attempted": False,
    }


def known_cost(meta: dict) -> float | None:
    """The cost that the engine reports, or None if it is not a usable number."""
    cost = meta.get("cost_usd")
    if isinstance(cost, bool) or not isinstance(cost, (int, float)):
        return None
    return cost if math.isfinite(cost) and cost >= 0 else None


def call_engine(row: dict, sample: dict, settings: dict, runner: Runner) -> None:
    """Read one page and add the result to its row. An exception becomes an error row."""
    name = row["engine"]
    row["attempted"] = True
    try:
        text, meta = runner(name, sample, settings)
        if meta.get("status") not in {"success", "error"}:
            raise ValueError("Adapter must declare success/error")
        row["text"] = text
        row["cost_usd"] = known_cost(meta)
        # Check it before the merge: metadata that is not JSON must not stop the run.
        json.dumps(meta, allow_nan=False)
        if meta["status"] == "success" and not text.strip():
            meta = {**meta, "status": "error", "reason": "empty output"}
        # The metadata of an engine must not replace the engine or the page of the row.
        fixed = {key: row[key] for key in ("text", "cost_usd", "engine", "document")}
        row.update({**meta, **fixed})
        row.update(score_output(text, meta, sample))
    except (ImportError, FileNotFoundError) as exc:
        row.update(status="error", reason=f"{NOT_INSTALLED}: {type(exc).__name__}")
    except Exception as exc:
        # Do not save the message: SDK errors can repeat documents or credentials.
        row.update(
            status="error", reason=f"{type(exc).__name__}; inspect locally for details"
        )
        code = getattr(exc, "status_code", getattr(exc, "code", None))
        if isinstance(code, int):
            row["http_status"] = code


def needs_review(row: dict) -> bool:
    """True if the page failed, has no score, or differs from its reference.

    A table or field that the engine does not return is `unsupported` and does not count.
    """
    metrics = row["metrics"]
    return (
        row["status"] != "success"
        or row["evaluation_status"] != "scored"
        or not metrics.get("text_exact", False)
        or metrics.get("all_fields_exact") is False
        or metrics.get("table_exact") is False
        or metrics.get("reading_order_accuracy", 1) < 1
    )


def run_benchmark(
    manifest: str | Path,
    names: list[str],
    output: str | Path,
    *,
    allow_remote: bool = False,
    settings: dict | None = None,
    runner: Runner | None = None,
) -> list[dict]:
    """Write one row for each engine and page, in order, and return the rows.

    With your own `runner`, the names of the engines are free.
    """
    settings = settings or {}
    check_selection(names, settings, tuple(names) if runner else ENGINE_NAMES)
    samples = load_manifest(manifest)
    identity = run_identity(Path(manifest))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    # One page after the other: pages in parallel would distort the times.
    with output.open("x", encoding="utf-8") as stream:
        for name in names:
            for sample in samples:
                config = settings.get(name, {})
                row = plan_row(name, sample, config, identity)
                start = time.perf_counter()
                if name not in REMOTE or allow_remote:
                    call_engine(row, sample, config, runner or _run)
                row["wall_ms"] = (time.perf_counter() - start) * 1000
                row["review_required"] = needs_review(row)
                stream.write(
                    json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                )
                stream.flush()
                records.append(row)
    return records


def summarize(records: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in records:
        groups[row["engine"]].append(row)
    return [summarize_engine(name, rows) for name, rows in groups.items()]


def summarize_engine(name: str, rows: list[dict]) -> dict:
    successful = [r for r in rows if r["status"] == "success"]
    scored = [r["metrics"] for r in rows if r.get("evaluation_status") == "scored"]
    known = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
    unknown = sum(r.get("attempted", True) and r.get("cost_usd") is None for r in rows)
    chars = sum(m.get("reference_chars", 0) for m in scored)
    words = sum(m.get("reference_words", 0) for m in scored)
    char_edits = sum(m.get("char_edits", 0) for m in scored)
    word_edits = sum(m.get("word_edits", 0) for m in scored)
    times = [r["latency_ms"] for r in successful if r.get("latency_ms") is not None]
    return {
        "engine": name,
        "planned": len(rows),
        "attempted": sum(r.get("attempted", True) for r in rows),
        "successes": len(successful),
        "completion_rate": len(successful) / len(rows),
        "scored": len(scored),
        "score_coverage": len(scored) / len(rows),
        # Divided by all planned pages: a failed, skipped or unscored page counts as zero.
        "all_planned_text_quality": sum(m.get("text_quality", 0) for m in scored)
        / len(rows),
        "conditional_corpus_cer": char_edits / chars if chars else None,
        "conditional_corpus_wer": word_edits / words if words else None,
        "known_cost_usd": sum(known),
        "unknown_cost_attempts": unknown,
        "usd_per_success": sum(known) / len(successful)
        if successful and not unknown
        else None,
        "warm_p50_ms": statistics.median(times) if times else None,
        "warm_p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1]
        if times
        else None,
        "review_fraction": sum(r["review_required"] for r in rows) / len(rows),
    }


def summary_table(summaries: list[dict]) -> str:
    """The summary in the order in which to read it: completed pages before error rates."""

    def show(value: float | None, form: str, missing: str = "-") -> str:
        return missing if value is None else format(value, form)

    header = (
        "engine",
        "completed",
        "scored",
        "error rate",
        "quality, all pages",
        "to review",
        "median ms",
        "USD per page",
    )
    body = [
        (
            s["engine"],
            f"{s['successes']} of {s['planned']}",
            str(s["scored"]),
            show(s["conditional_corpus_cer"], ".1%"),
            show(s["all_planned_text_quality"], ".3f"),
            show(s["review_fraction"], ".0%"),
            show(s["warm_p50_ms"], ".0f"),
            show(s["usd_per_success"], ".4f", missing="unknown"),
        )
        for s in summaries
    ]
    widths = [max(map(len, column)) for column in zip(header, *body, strict=True)]
    return "\n".join(
        "  ".join(
            cell.ljust(width) for cell, width in zip(line, widths, strict=True)
        ).rstrip()
        for line in (header, *body)
    )


def what_to_do(name: str, reason: str) -> str:
    """The next step for the reader when an engine did not read a page."""
    if reason == NOT_ALLOWED:
        return "add --allow-remote to upload the pages; the provider can charge you"
    if not reason.startswith(NOT_INSTALLED):
        return ""
    extra = "docling" if name.startswith("docling-") else name
    step = f"run `uv sync --locked --extra {extra}`"
    if name == "tesseract":
        step += " and install the program: brew install tesseract, apt install tesseract-ocr"
    if name == "paddle":
        step += " and install PaddlePaddle for your platform"
    return step


def problems(records: list[dict]) -> list[str]:
    """One line for each engine and reason why pages were not read."""
    counts = Counter(
        (row["engine"], row["status"], row["reason"])
        for row in records
        if row["status"] != "success"
    )
    lines = []
    for (name, status, reason), pages in counts.items():
        step = what_to_do(name, reason)
        lines.append(
            f"{name}: {pages} page(s) {status}: {reason}"
            + (f"; {step}" if step else "")
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--engines", nargs="+", choices=ENGINE_NAMES, default=["tesseract"]
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New JSONL file; existing files are never overwritten",
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Allow document uploads and possible API spend for selected engines",
    )
    parser.add_argument(
        "--settings",
        type=Path,
        help="JSON mapping engine names to adapter kwargs; no credentials",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print the whole summary as JSON"
    )
    args = parser.parse_args(argv)
    try:
        rows = run_benchmark(
            args.manifest,
            args.engines,
            args.output,
            allow_remote=args.allow_remote,
            settings=json.loads(args.settings.read_text()) if args.settings else None,
        )
    except FileExistsError:
        parser.error(f"{args.output} exists already; choose a new file")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    summaries = summarize(rows)
    if args.json:
        print(json.dumps(summaries, indent=2, allow_nan=False))
    else:
        print(summary_table(summaries))
    for line in problems(rows):
        print(line, file=sys.stderr)
    return 0 if all(s["successes"] for s in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
