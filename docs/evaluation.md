# How the evaluation works

Read this before you add your own pages, change the settings of an engine or publish a result.

## The manifest

A manifest is a JSON file that lists the pages. `scripts/make_manifest.py` writes one for a folder of images.

```json
{
  "schema_version": 1,
  "samples": [
    {
      "id": "invoice",
      "image": "invoice.png",
      "reference": "invoice.reference.json",
      "image_sha256": "e68128ac…",
      "reference_sha256": "65303692…",
      "protocol": "all visible text in reading order",
      "reviewed": true
    }
  ]
}
```

- `image` and `reference` are paths inside the folder of the manifest. If a file has changed since its hash was written, the
  run stops before the first page.
- `protocol` says in your words what the reference contains, for example "the item lines only, without the header".
- `reviewed` is `true` only after a person compared the reference with the image.
- You can add more keys, such as the dataset, its revision or its license. They are copied into every result row.

One image is one page. A file with more than one page gives an error row. To use a PDF, render its pages first, always with the same
program and resolution, and note both in the manifest. If a PDF has a text layer, compare that text too: it is free.

The reference is a JSON file as well:

```json
{
  "text": "OCR DEMO\nTea 2 4.00\nTotal 8.00",
  "output_format": "text",
  "fields": {"total": "8.00", "tax": null},
  "table": [["Tea", "2", "4.00"]]
}
```

Only `text` is required. `fields`, `table` and `reading_order` add further checks.

## Check a reference

Compare the text with the image: Is everything there? Is the order right? Are capital letters, punctuation and numbers the
same? Do not write words that the page does not show, such as the names of fields. If a part of the page cannot be read, cut
the image to the readable part, or leave `reviewed` at `false`. Never guess a text.

If you change a reference, its hash in the manifest must change too. Run `make_manifest.py` again, or replace the hash by
hand.

## The measures

| Measure | What it does | What it does not do |
| --- | --- | --- |
| Error rate (CER) | wrong, missing and extra characters, divided by the characters of the reference, over all scored pages | it says nothing about pages without a score |
| Word error rate (WER) | the same with words | |
| Text quality | 1 − edits / length of the longer text, averaged over all planned pages; a failed, skipped or unscored page counts as 0 | it is a measure of this project, not a standard |
| Fields | key and value must be equal; `null` means "the page says nothing", which is not the same as a missing key | |
| Table | each cell must be equal at the same row and column | it is not TEDS and does not understand merged cells |
| Reading order | the share of block pairs in the right order | it does not check whether the blocks were found |

Before the comparison, only two things change in a text: Unicode is normalized (NFC), and every run of whitespace becomes one
space. An error rate can be higher than 100% when an engine adds a lot of text. For a page without text, any output counts as
wrong characters, but the page has no error rate of its own.

Two outputs are compared only if they have the same format. Mistral and Docling return Markdown, so they need a Markdown
reference (`"output_format": "markdown"`). The program does not remove Markdown signs, because that changes the result.

None of the included engines returns `fields` or `reading_order`, and only Docling returns a `table`, when it finds exactly
one. In the other cases the row says `unsupported`, which is not a failure.

`review_required` compares a page with its reference. It shows how much work a person would have, but only for pages with a
known text. It is no confidence value for new pages. To accept pages without a check, calibrate a confidence value on other
pages than the ones you test with.

## Test your own engine

To score another program, or one that returns fields, pass a function as `runner`. It gets the name that you chose, the page
and the settings. It returns the text and a dictionary.

```python
from ocr_gauntlet.benchmark import run_benchmark, summarize, summary_table


def my_ocr(name, page, settings):
    text, total = read_page(page["image"])  # your program
    return text, {"status": "success", "output_format": "text", "fields": {"total": total}}


rows = run_benchmark("data/mine/manifest.json", ["my-ocr"], "results/my-ocr.jsonl", runner=my_ocr)
print(summary_table(summarize(rows)))
```

Add `latency_ms` and `cost_usd` to the dictionary if you know them.

## Engine settings

`--settings settings.json` passes options to the engines. The file may only name engines that you selected, and it must not
contain keys or tokens.

```json
{
  "tesseract": {"lang": "deu", "psm": 6},
  "docling-tesseract": {"output_format": "text"},
  "gemini": {"media_resolution": "medium"}
}
```

| Engine | Options and defaults |
| --- | --- |
| `tesseract` | `lang` (`eng`), `psm` (3), the page segmentation mode from 0 to 13 |
| `paddle` | `ocr_version` (`PP-OCRv5`), `lang` (`en`) |
| `docling-…` | `output_format`: `markdown` (default) or `text` |
| `dots-ocr` | `model_revision` and `runtime` are required; `base_url` (`http://localhost:8000/v1`), `model` |
| `gemini` | `model` (`gemini-3.8-flash`), `media_resolution`: `low`, `medium`, `high` (default) |
| `mistral` | `model` (`mistral-ocr-4-1`) |

To compare two settings of one engine, make two runs with two output files. Both must show the same `manifest_sha256`.

- **Tesseract** needs the language files for `lang`.
- **PaddleOCR** needs PaddlePaddle, which is a separate package for each platform. PaddlePaddle 3.3.1 was tested on a Mac with
  an ARM processor. The adapter recognizes lines of text. It is not PaddleOCR-VL, the model that reads whole documents.
- **Docling** with `output_format: text` joins its text blocks and the cells of each table row by row. Its Markdown stays in
  the row too. `docling-granite` uses a fixed revision of `ibm-granite/granite-docling-258M`.
- **dots.ocr** runs on your own server. Follow the [project's instructions](https://github.com/studio-dots-ai/dots.ocr) for
  the model that you serve. `model_revision` is the commit of the model, for example
  `c0111ce6bc07803dbc267932ffef0ae3a51dc951`, and `runtime` is the server and its version, for example `vllm 0.11.0`. The
  prompt here asks for plain text, so the result is not the parsing score that the authors publish.
- **Gemini** runs with temperature 0 and little thinking. Thinking tokens count as output tokens.
- **Mistral** costs $4 for 1,000 pages without annotations.

## Time and cost

`latency_ms` is the time for one page. `init_ms` is the time to load a model and is 0 when the model is loaded already. Pages
run one after the other, so these numbers do not show how many pages a GPU can read at the same time.

Costs of hosted engines are estimates from published prices, with the date of the last check in each row. If a call fails and
returns no usage, its cost is unknown, and so is the cost for each page of that engine. A local engine costs 0 here: that
leaves out hardware, electricity and the time of people. The
[cost notebook](../notebooks/03_cost_calculator.ipynb) adds them. Each page gets one attempt, with a time limit of two minutes for
Tesseract and the hosted engines.

## Datasets

| Dataset | Content | How to use it here |
| --- | --- | --- |
| [CORD](https://github.com/clovaai/cord) | photos of receipts | `scripts/download_samples.py --dataset cord` |
| [IAM](https://huggingface.co/datasets/Teklia/IAM-line) | handwritten lines | `--dataset iam`; for research only, the terms of the original dataset apply |
| [OmniDocBench](https://github.com/opendatalab/OmniDocBench) | whole pages with tables, formulas and reading order | use its own evaluator, it measures structure |
| [FUNSD](https://guillaumejaume.github.io/FUNSD/) | forms | not included: its word lists are not in reading order |

Both downloads use a fixed revision and set `reviewed` to `false`, because the annotations can leave out visible text.
`scripts/prepare_reviewed_cord.py` cuts one region from the second CORD receipt and adds a text that a person has checked.
One region shows that the program works. It does not say which engine is better.

For a real comparison, choose the pages before you see any output. Report every chosen page. Report receipts, forms,
handwriting and languages separately. Public datasets can be part of the training data of a model, so test with your own pages
too.

## Publish a result

Keep the manifest and the JSONL file. Each row has the run ID, the hashes of the image, the reference, the manifest and the
code, the Git commit and the settings. If `git_dirty` is `true`, keep the changes too. The rows contain the text of your
documents: do not publish them without a check.
