"""Regression checks for comparison validity; no external OCR calls or weights."""

import json
import math
import runpy
from datetime import date
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from PIL import Image

from ocr_gauntlet import engines
from ocr_gauntlet.benchmark import main, run_benchmark, score_output, summarize
from ocr_gauntlet.metrics import (
    cer,
    cost_scenario,
    field_metrics,
    normalize_text,
    reading_order_accuracy,
    table_metrics,
    wer,
)
from ocr_gauntlet.utils import load_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_metric_boundaries_and_task_separation():
    assert cer("abc", "abc") == wer("a b", "a b") == 0
    assert cer("abc", "a") == 2
    assert math.isinf(cer("x", "")) and math.isinf(wer("x", ""))
    assert normalize_text(" E\u0301  A\n") == "É A"
    assert not field_metrics({}, {"tax": None})["all_fields_exact"]
    assert field_metrics({"tax": None}, {"tax": None})["all_fields_exact"]
    assert field_metrics({"x": "1", "extra": "2"}, {"x": "1"})["field_precision"] == 0.5
    assert not table_metrics([["1", "2"]], [["2", "1"]])["table_exact"]
    assert reading_order_accuracy(["b", "a"], ["a", "b"]) == 0
    assert reading_order_accuracy(["a"], ["a", "b"]) == 0
    assert cost_scenario(1000, hourly_usd=0.50)["monthly_usd"] == 360
    assert not cost_scenario(1_000_000, hourly_usd=0.5)["capacity_sufficient"]
    with pytest.raises(ValueError):
        cost_scenario(1, utilization=0)


def test_cord_never_serializes_semantic_keys_into_gold():
    reference_for = runpy.run_path(str(ROOT / "scripts/download_samples.py"))[
        "reference_for"
    ]
    ref = reference_for(
        "cord",
        {
            "ground_truth": json.dumps(
                {
                    "gt_parse": {"total_price": "8.00"},
                    "valid_line": [{"words": [{"text": "Total"}, {"text": "8.00"}]}],
                }
            )
        },
    )
    assert ref["text"] == "Total 8.00"
    assert ref["fields"] == {"total_price": "8.00"}
    with pytest.raises(ValueError):
        reference_for("cord", {"ground_truth": '{"gt_parse": {}}'})


@pytest.mark.parametrize("cost", ["0.1", True, -1])
def test_unknown_cost_stays_unknown(tmp_path, cost):
    make = runpy.run_path(str(ROOT / "scripts/make_fixture.py"))["make_fixture"]

    def runner(name, sample, settings):
        return "example", {
            "status": "success",
            "cost_usd": cost,
            "output_format": "text",
        }

    rows = run_benchmark(
        make(tmp_path / "data"), ["tesseract"], tmp_path / "run", runner=runner
    )
    assert all(row["cost_usd"] is None for row in rows)
    assert summarize(rows)[0]["usd_per_success"] is None


def test_failure_denominators_and_hashes(tmp_path):
    make = runpy.run_path(str(ROOT / "scripts/make_fixture.py"))["make_fixture"]
    manifest = make(tmp_path / "data")
    calls = []

    def runner(name, sample, settings):
        calls.append(name)
        if sample["id"] == "letter":
            return "partial", {
                "status": "error",
                "reason": "truncated",
                "cost_usd": 0.2,
                "output_format": "text",
            }
        return sample["target"]["text"], {
            "status": "success",
            "cost_usd": 0.1,
            "output_format": "text",
        }

    output = tmp_path / "results.jsonl"
    rows = run_benchmark(manifest, ["tesseract", "gemini"], output, runner=runner)
    assert len(rows) == 4 and calls == ["tesseract", "tesseract"]
    summary = summarize(rows)
    assert summary[0]["completion_rate"] == 0.5
    assert summary[0]["all_planned_text_quality"] == 0.5
    assert summary[0]["usd_per_success"] == pytest.approx(0.3)
    assert summary[1]["attempted"] == 0 and summary[1]["completion_rate"] == 0
    assert len(output.read_text().splitlines()) == 4
    rows[1]["cost_usd"] = None
    assert summarize(rows)[0]["usd_per_success"] is None
    with pytest.raises(FileExistsError):
        run_benchmark(manifest, ["tesseract"], output, runner=runner)
    sample = load_manifest(manifest)[0]
    meta = {"status": "success", "output_format": "markdown"}
    assert score_output("# OCR DEMO", meta, sample)["evaluation_status"] == "not_scored"
    sample["reviewed"] = False
    assert (
        score_output("x", {**meta, "output_format": "text"}, sample)[
            "evaluation_status"
        ]
        == "not_scored"
    )
    Path(sample["reference"]).write_text("tampered")
    with pytest.raises(ValueError, match="Hash mismatch"):
        load_manifest(manifest)


def demo_manifest(folder):
    return runpy.run_path(str(ROOT / "scripts/make_fixture.py"))["make_fixture"](folder)


def test_error_rate_hides_the_page_that_was_lost(tmp_path):
    """The numbers of the first figure in the README."""

    def runner(name, sample, settings):
        text = sample["target"]["text"]
        if name == "tesseract":  # engine A: reads both pages, one wrong digit on each
            text = text.replace("8.00", "3.00").replace("12345", "12845")
        elif sample["id"] == "letter":  # engine B: stops after the first line
            meta = {"status": "error", "reason": "incomplete response: MAX_TOKENS"}
            return "Dear reader,", {**meta, "cost_usd": 0.2, "output_format": "text"}
        return text, {"status": "success", "cost_usd": 0.1, "output_format": "text"}

    rows = run_benchmark(
        demo_manifest(tmp_path / "data"),
        ["tesseract", "paddle"],
        tmp_path / "rows.jsonl",
        runner=runner,
    )
    a, b = summarize(rows)
    assert (a["successes"], b["successes"]) == (2, 1)
    assert a["conditional_corpus_cer"] == pytest.approx(2 / 109)
    assert b["conditional_corpus_cer"] == 0
    assert a["all_planned_text_quality"] == pytest.approx(0.981, abs=0.0005)
    assert b["all_planned_text_quality"] == 0.5
    assert a["usd_per_success"] == pytest.approx(0.1)
    assert b["usd_per_success"] == pytest.approx(0.3)
    assert (a["review_fraction"], b["review_fraction"]) == (1, 0.5)


def test_manifest_for_own_pages(tmp_path):
    make = runpy.run_path(str(ROOT / "scripts/make_manifest.py"))["make_manifest"]
    Image.new("RGB", (5, 5)).save(tmp_path / "letter.png")
    with pytest.raises(ValueError, match="letter.txt is missing"):
        make(tmp_path, reviewed=True)
    (tmp_path / "letter.txt").write_text("Grüße aus Berlin", encoding="utf-8")
    [sample] = load_manifest(make(tmp_path, reviewed=True))
    assert sample["target"]["text"] == "Grüße aus Berlin" and sample["reviewed"]


def test_own_engine_can_return_fields(tmp_path):
    def my_ocr(name, page, settings):
        meta = {"status": "success", "output_format": "text"}
        return page["target"]["text"], {
            **meta,
            "fields": {"total": "3.00", "tax": None},
        }

    make = runpy.run_path(str(ROOT / "scripts/make_fixture.py"))["make_fixture"]
    manifest = make(tmp_path / "demo")
    [receipt, letter] = run_benchmark(
        manifest, ["my-ocr"], tmp_path / "rows", runner=my_ocr
    )
    assert (
        receipt["metrics"]["text_exact"] and not receipt["metrics"]["all_fields_exact"]
    )
    assert receipt["review_required"] and not letter["review_required"]
    with pytest.raises(ValueError, match="Select unique engines"):
        run_benchmark(manifest, ["my-ocr"], tmp_path / "other")


def test_command_tells_what_is_missing(tmp_path, monkeypatch, capsys):
    def no_package(*args, **kwargs):
        raise ModuleNotFoundError("No module named 'pytesseract'")

    monkeypatch.setattr(engines, "run_tesseract", no_package)
    manifest, output = str(demo_manifest(tmp_path / "data")), tmp_path / "rows.jsonl"
    command = [manifest, "--engines", "tesseract", "gemini", "--output", str(output)]
    assert main(command) == 1
    printed = capsys.readouterr()
    assert "0 of 2" in printed.out
    assert "uv sync --locked --extra tesseract" in printed.err
    assert "--allow-remote" in printed.err
    assert len(output.read_text().splitlines()) == 4
    with pytest.raises(SystemExit) as stopped:  # it never replaces a file
        main(command)
    assert stopped.value.code == 2 and "exists already" in capsys.readouterr().err


def test_command_accepts_a_perfect_run(tmp_path, monkeypatch, capsys):
    texts = iter(["OCR DEMO Item Qty Price Tea 2 4.00 Total 8.00"] * 2)
    meta = {"status": "success", "output_format": "text", "cost_usd": 0.0}
    monkeypatch.setattr(engines, "run_tesseract", lambda image: (next(texts), meta))
    manifest = demo_manifest(tmp_path / "data")
    assert main([str(manifest), "--output", str(tmp_path / "a.jsonl"), "--json"]) == 0
    [summary] = json.loads(capsys.readouterr().out)
    # The receipt is right. Its table and fields are not returned, which is no mistake.
    assert summary["successes"] == 2 and summary["review_fraction"] == 0.5


def test_exception_and_empty_results_are_persisted(tmp_path):
    make = runpy.run_path(str(ROOT / "scripts/make_fixture.py"))["make_fixture"]
    manifest = make(tmp_path / "data")

    def runner(name, sample, settings):
        if sample["id"] == "receipt":
            raise RuntimeError("SECRET must not be written")
        return "", {"status": "success", "cost_usd": 0.03}

    output = tmp_path / "out.jsonl"
    rows = run_benchmark(manifest, ["tesseract"], output, runner=runner)
    assert all(r["status"] == "error" for r in rows)
    assert "SECRET" not in output.read_text()
    assert rows[1]["cost_usd"] == 0.03


def test_gemini_price_identity_and_thinking():
    usage = {
        "prompt_token_count": 1000,
        "candidates_token_count": 100,
        "thoughts_token_count": 200,
    }
    cost, basis = engines.gemini_cost(engines.GEMINI_MODEL, usage, date(2026, 9, 6))
    assert cost == pytest.approx((1000 * 0.75 + 300 * 3.75) / 1_000_000)
    assert basis["model"] == "gemini-3.8-flash"
    assert engines.gemini_cost("other", usage)[0] is None
    assert engines.gemini_cost(engines.GEMINI_MODEL, None)[0] is None
    assert engines.gemini_cost(engines.GEMINI_MODEL, usage, date(2027, 1, 1))[
        0
    ] == pytest.approx(cost * 2)


def test_gemini_real_sdk_response_contract(monkeypatch):
    genai = pytest.importorskip("google.genai")
    from google.genai import types

    response = types.GenerateContentResponse(
        model_version="gemini-3.8-flash-version-test",
        response_id="test-id",
        candidates=[
            types.Candidate(
                finish_reason="STOP",
                content=types.Content(parts=[types.Part(text="Hello")]),
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=100, candidates_token_count=10, thoughts_token_count=20
        ),
    )
    client = MagicMock()
    client.__enter__.return_value = client
    client.models.generate_content.return_value = response
    monkeypatch.setattr(genai, "Client", lambda **kwargs: client)
    text, meta = engines.run_gemini(
        Image.new("RGB", (5, 5)), api_key="stub", media_resolution="medium"
    )
    assert text == "Hello" and meta["status"] == "success"
    assert meta["model_returned"] == response.model_version
    assert meta["request_id"] == "test-id"
    call = client.models.generate_content.call_args.kwargs
    assert call["model"] == "gemini-3.8-flash"
    assert call["config"].media_resolution.value == "MEDIA_RESOLUTION_MEDIUM"
    response.candidates[0].finish_reason = types.FinishReason.MAX_TOKENS
    assert (
        engines.run_gemini(Image.new("RGB", (5, 5)), api_key="stub")[1]["status"]
        == "error"
    )
    response.candidates = []
    assert (
        engines.run_gemini(Image.new("RGB", (5, 5)), api_key="stub")[1]["status"]
        == "error"
    )
    with pytest.raises(ValueError):
        engines.run_gemini(
            Image.new("RGB", (5, 5)), api_key="stub", media_resolution="ignored"
        )


def test_docling_real_constructor_without_models(monkeypatch):
    module = pytest.importorskip("docling.document_converter")
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        EasyOcrOptions,
        TesseractCliOcrOptions,
    )
    from docling.pipeline.vlm_pipeline import VlmPipeline

    initialized = []
    monkeypatch.setattr(
        module.DocumentConverter,
        "initialize_pipeline",
        lambda self, fmt: initialized.append(fmt),
    )
    engines._docling_converter.cache_clear()
    t = engines._docling_converter("tesseract", False)
    e = engines._docling_converter("easyocr", False)
    v = engines._docling_converter("tesseract", True)
    for fmt in [InputFormat.IMAGE, InputFormat.PDF]:
        assert isinstance(
            t.format_to_options[fmt].pipeline_options.ocr_options,
            TesseractCliOcrOptions,
        )
        assert isinstance(
            e.format_to_options[fmt].pipeline_options.ocr_options, EasyOcrOptions
        )
        for converter in (t, e):
            options = converter.format_to_options[fmt].pipeline_options.ocr_options
            assert options.mode == "full_page"
        assert v.format_to_options[fmt].pipeline_cls is VlmPipeline
    assert engines._docling_converter("tesseract", False) is t
    assert len(initialized) == 6
    with pytest.raises(ValueError):
        engines._docling_converter("wrong", False)
    engines._docling_converter.cache_clear()


def test_docling_partial_table_failure(monkeypatch):
    table = NS(export_to_dataframe=MagicMock(side_effect=ValueError("broken table")))
    doc = NS(
        tables=[table],
        export_to_markdown=lambda: "text",
        export_to_dict=lambda: {},
        iterate_items=lambda: [(NS(text="text"), 0)],
    )
    result = NS(document=doc, errors=[], status="success")
    converter = NS(convert=lambda *args, **kwargs: result)
    wrapped = MagicMock(return_value=converter)
    wrapped.cache_info.return_value = NS(hits=0)
    monkeypatch.setattr(engines, "_docling_converter", wrapped)
    text, meta = engines.run_docling("test.png")
    assert meta["status"] == "error" and "table export" in meta["reason"]
    assert meta["tables_found"] == 1 and meta["tables"] == [] and text == "text"


def test_docling_placeholder_is_not_success(monkeypatch):
    doc = NS(
        tables=[],
        export_to_markdown=lambda: "<!-- image -->",
        export_to_dict=lambda: {},
        iterate_items=lambda: [],
    )
    wrapped = MagicMock(
        return_value=NS(
            convert=lambda *a, **k: NS(document=doc, errors=[], status="success")
        )
    )
    wrapped.cache_info.return_value = NS(hits=0)
    monkeypatch.setattr(engines, "_docling_converter", wrapped)
    assert engines.run_docling("test.png")[1]["status"] == "error"


def test_docling_text_and_table_projection(monkeypatch):
    grid = [[NS(text="Item"), NS(text="Price")], [NS(text="Tea"), NS(text="8")]]
    table = NS(
        data=NS(grid=grid),
        export_to_dataframe=lambda **kw: NS(to_json=lambda **kw: "{}"),
    )
    doc = NS(
        tables=[table],
        export_to_markdown=lambda: "|Item|Price|",
        export_to_dict=lambda: {},
        iterate_items=lambda: [(NS(text="Receipt"), 0), (table, 0)],
    )
    wrapped = MagicMock(
        return_value=NS(
            convert=lambda *a, **k: NS(document=doc, errors=[], status="success")
        )
    )
    wrapped.cache_info.return_value = NS(hits=0)
    monkeypatch.setattr(engines, "_docling_converter", wrapped)
    text, meta = engines.run_docling("test.png", output_format="text")
    assert text == "Receipt\nItem Price\nTea 8"
    assert meta["table"] == [["Item", "Price"], ["Tea", "8"]]
    assert meta["markdown"] == "|Item|Price|" and meta["status"] == "success"


def test_paddle_predict_retains_native_blocks(monkeypatch):
    pytest.importorskip("numpy")
    data = {"res": {"rec_texts": ["Hello", "world"], "rec_scores": [0.8, 0.9]}}
    wrapped = MagicMock(return_value=NS(predict=lambda _: [NS(json=data)]))
    wrapped.cache_info.return_value = NS(hits=0)
    monkeypatch.setattr(engines, "_paddle", wrapped)
    text, meta = engines.run_paddle(Image.new("RGB", (5, 5)))
    assert text == "Hello\nworld" and meta["blocks"][0]["rec_scores"] == [0.8, 0.9]


def test_mistral_preserves_incomplete_spend(monkeypatch):
    mistralai = pytest.importorskip("mistralai")
    from mistralai.models import OCRResponse

    response = OCRResponse(
        model="mistral-ocr-4-1", pages=[], usage_info={"pages_processed": 1}
    )
    client = MagicMock()
    client.__enter__.return_value = client
    client.ocr.process.return_value = response
    monkeypatch.setattr(mistralai, "Mistral", lambda **kwargs: client)
    _, meta = engines.run_mistral_ocr(Image.new("RGB", (5, 5)), api_key="stub")
    assert meta["status"] == "error" and meta["cost_usd"] == 0.004
    assert client.ocr.process.call_args.kwargs["model"] == "mistral-ocr-4-1"
    assert client.ocr.process.call_args.kwargs["retries"] is None


def test_dots_truncation_and_identity(monkeypatch):
    openai = pytest.importorskip("openai")
    from openai.types.chat import ChatCompletion

    response = ChatCompletion(
        id="stub",
        created=0,
        model="served-model",
        object="chat.completion",
        choices=[
            {
                "index": 0,
                "finish_reason": "length",
                "message": {"role": "assistant", "content": "partial"},
            }
        ],
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    )
    client = MagicMock()
    client.__enter__.return_value = client
    client.chat.completions.create.return_value = response
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: client)
    text, meta = engines.run_dots_ocr(
        Image.new("RGB", (5, 5)), model_revision="abc", runtime="vllm-test"
    )
    assert text == "partial" and meta["status"] == "error"
    assert (
        meta["model_returned"] == "served-model" and meta["usage"]["total_tokens"] == 15
    )
    with pytest.raises(ValueError, match="model_revision"):
        engines.run_dots_ocr(Image.new("RGB", (5, 5)))


def test_adapter_metadata_cannot_replace_sample_identity(tmp_path):
    make = runpy.run_path(str(ROOT / "scripts/make_fixture.py"))["make_fixture"]
    manifest = make(tmp_path / "data")

    def runner(name, sample, settings):
        return "text", {
            "status": "success",
            "output_format": "text",
            "engine": "wrong",
            "document": {"native": True},
        }

    rows = run_benchmark(
        manifest, ["tesseract"], tmp_path / "rows.jsonl", runner=runner
    )
    assert [r["document"] for r in rows] == ["receipt", "letter"]
    assert all(r["engine"] == "tesseract" for r in rows)
