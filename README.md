# ocr-gauntlet

Run several OCR engines on the same page images, and see which of them really reads your documents.

It is for engineers who must choose an OCR engine for their own scans. The program writes one result row for every engine and
page, also when the engine fails, and compares the text with a text that you checked. It belongs to the article
[OCR in 2026: Classical Pipelines, VLMs, and Document AI](https://slavadubrov.com/blog/2026/03/04/ocr-guide/). It does not
rank the engines: the result depends on your pages.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/same-receipt.dark.svg">
  <img alt="A photo of a receipt with five lines and the total 91000. Tesseract with default settings has an error rate of 78% and finds no total. With page mode 6 it has an error rate of 6%, but it reads the total as 391000." src="docs/diagrams/same-receipt.svg" width="840">
</picture>

## First run

You need [uv](https://docs.astral.sh/uv/), Make, Git and the program Tesseract: `brew install tesseract` on macOS,
`sudo apt install tesseract-ocr` on Debian and Ubuntu. No API key is needed.

```bash
git clone https://github.com/slavadubrov/ocr-gauntlet
cd ocr-gauntlet
make setup
make demo
```

`make demo` draws a receipt and a letter, reads them with Tesseract and prints the summary:

```text
engine     completed  scored  error rate  quality, all pages  to review  median ms  USD per page
tesseract  2 of 2     2       0.0%        1.000               0%         94         0.0000
```

Two clean, drawn pages only show that the installation works. The recognized text is in `results/`.

## Compare engines on your own pages

1. Put the images into a folder, one page in each PNG or JPG file. Write the visible text of each page into a text file
   with the same name: `invoice.png` and `invoice.txt`.
2. Write the manifest, a list of the pages with their hashes. `--reviewed` says that you compared every text with its
   image. Without it, no page gets a score.

   ```bash
   uv run --locked python scripts/make_manifest.py data/mine --reviewed
   ```

3. Install the engines and run them. `uv sync` removes the extras that you leave out, so name all of them in one command.

   ```bash
   uv sync --locked --extra tesseract --extra gemini
   cp .env.example .env    # add your GEMINI_API_KEY
   uv run --env-file .env ocr-gauntlet data/mine/manifest.json \
     --engines tesseract gemini --allow-remote --output results/mine.jsonl
   ```

Without your own scans, start with the receipt of the figure above. It comes from the
[CORD dataset](https://github.com/clovaai/cord), and its text is checked:

```bash
uv sync --locked --extra tesseract --extra datasets
uv run python scripts/download_samples.py --dataset cord --count 2 --output data/cord
uv run python scripts/prepare_reviewed_cord.py data/cord/manifest.json data/cord-region
uv run ocr-gauntlet data/cord-region/manifest.json --engines tesseract --output results/cord.jsonl
```

The error rate is 77.8% with Tesseract 5.5.6. Now change one setting, and it falls to 5.6%:

```bash
echo '{"tesseract": {"psm": 6}}' > results/psm6.json
uv run ocr-gauntlet data/cord-region/manifest.json --engines tesseract \
  --settings results/psm6.json --output results/cord-psm6.jsonl
```

## The engines

| `--engines` | Extra | Also needed | Price | Compared with plain text |
| --- | --- | --- | --- | --- |
| `tesseract` | `tesseract` | the program Tesseract | free | yes |
| `paddle` | `paddle` | [PaddlePaddle](https://www.paddleocr.ai/latest/en/quick_start.html) for your platform | free | yes |
| `docling-tesseract`, `docling-easyocr`, `docling-granite` | `docling` | Tesseract for the first one | free | with the setting `output_format: text` |
| `dots-ocr` | `dots-ocr` | [dots.ocr](https://github.com/studio-dots-ai/dots.ocr) on your own server | your server | yes |
| `gemini` | `gemini` | `GEMINI_API_KEY` | $1.50 in, $7.50 out for 1M tokens; half of it until 31 December 2026 | yes |
| `mistral` | `mistral` | `MISTRAL_API_KEY` | $4 for 1,000 pages | no, it returns Markdown |

Prices are from 29 December 2026. PaddleOCR and Docling download their models at the first run. The last three upload your
pages, so they run only with `--allow-remote`.
[Engine settings](docs/evaluation.md#engine-settings) explains `--settings` and the models.

## How a page gets its score

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/where-a-page-counts.dark.svg">
  <img alt="A page passes six checks: hashes match, upload allowed, engine runs, answer complete, reference reviewed, same format. A no gives the status skipped, error, or success without a score. Four bars show which results the counts planned, attempted, completed and scored contain." src="docs/diagrams/where-a-page-counts.svg" width="840">
</picture>

Every row keeps the raw answer, the time, the cost, the settings and the reason of a failure. The program never changes a
text to make it fit: case, numbers and punctuation count, and only whitespace is joined. The result file is new for each
run; an existing file is never replaced.

## Read the summary

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/lost-page.dark.svg">
  <img alt="Two engines read a receipt and a letter. Engine A reads both with one wrong character on each. Engine B stops in the letter. The error rate is 1.8% for A and 0.0% for B, because the lost page is not in it. A is better in completed pages, in text quality over all planned pages, and in the cost for each completed page." src="docs/diagrams/lost-page.svg" width="840">
</picture>

A page that an engine loses has no error rate. So look at the completed pages first, and at the error rate after that.

| Column | Meaning |
| --- | --- |
| completed | pages with a whole answer. An engine that loses a third of the pages is no candidate. |
| scored | completed pages that could be compared with a reference |
| error rate | wrong, missing and extra characters for each character of the scored pages (CER) |
| quality, all pages | 1 for a perfect page, 0 for a lost or unscored page, averaged over all pages |
| to review | pages that failed, have no score or differ from the reference |
| median ms | time for one page, without the start of the model |
| USD per page | cost of all calls, also the failed ones, for each completed page. `unknown` if one cost is unknown. |

`--json` prints all values, also the word error rate and the slowest 5%. The command exits with 1 if an engine completed no
page, and it says what to install.

## Notebooks

- [`01_gauntlet.ipynb`](notebooks/01_gauntlet.ipynb): run engines, plot the results and read the texts (`make notebook`)
- [`02_docling_deep_dive.ipynb`](notebooks/02_docling_deep_dive.ipynb): Docling with Tesseract, EasyOCR and Granite
- [`03_cost_calculator.ipynb`](notebooks/03_cost_calculator.ipynb): the cost of one month with a GPU, retries and manual
  review

## Development

`make check` runs Ruff, Pyrefly, Skylos and the tests. The tests start no OCR engine and need no network. Python 3.14 is the
default; 3.12 is the oldest supported version. [How the evaluation works](docs/evaluation.md) describes the manifest, the
metrics and the datasets.

The code has the [Apache 2.0 license](LICENSE). Datasets and models have their own licenses.
