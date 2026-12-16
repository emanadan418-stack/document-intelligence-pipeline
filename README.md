# Document Intelligence Pipeline

Extract structured information from PDF contracts using local LLMs, with no paid APIs required.

## Features

- **PDF parsing** — native text extraction via PyMuPDF; optional OCR for scanned documents
- **Structured extraction** — 10 contract fields with supporting evidence and page references
- **Schema validation** — Pydantic v2 with retry on validation failure
- **Null-safe** — returns `null` for missing fields; never fabricates values
- **Evaluation** — precision, recall and F1 against CUAD annotations
- **Local-first** — runs entirely on CPU with Ollama; no API keys needed
- **Dashboard** — Streamlit UI with JSON download; FastAPI backend

## Extracted Fields

| Field | Description |
|-------|-------------|
| `contract_title` | Title or type of the contract |
| `effective_date` | Date the contract takes effect |
| `expiration_date` | Expiration or termination date |
| `parties` | Names of contracting parties |
| `governing_law` | Governing jurisdiction |
| `renewal_terms` | Automatic renewal conditions |
| `notice_period` | Required notice for termination |
| `payment_terms` | Payment schedule / due dates |
| `liability_limitations` | Liability caps and exclusions |
| `confidentiality_obligations` | NDA / confidentiality clauses |

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Install and start Ollama

Download from https://ollama.com and run:

```bash
ollama pull llama3.2:3b   # or llama3.1:8b for better accuracy
ollama serve
```

### 3. Configure environment

```bash
copy .env.example .env
# Edit .env to set OLLAMA_MODEL if needed
```

### 4. Run the Streamlit app

```bash
streamlit run app/streamlit_app.py
```

Open http://localhost:8501 and upload a PDF contract.

### 5. Or run the API

```bash
uvicorn src.api.main:app --reload
```

API docs at http://localhost:8000/docs

## Running Tests

```bash
pytest
```

Expected: 208 passed, 3 skipped (OCR tests skipped unless pytesseract installed).

## Optional: OCR for Scanned PDFs

```bash
# Windows
winget install UB-Mannheim.TesseractOCR

# Linux
apt install tesseract-ocr

# Then install Python bindings
pip install pytesseract Pillow
```

## Evaluation with CUAD

The pipeline evaluates against the **Contract Understanding Atticus Dataset (CUAD) v1**,
a human-annotated benchmark of 510 contracts with 41 clause categories.

### Dataset Setup

Download CUAD v1 from the official release:
<https://github.com/The-Atticus-Project/CUAD/releases>

Place the files under `data/cuad/`:

```
data/cuad/
├── CUAD_v1.json          # SQuAD-style JSON (all 510 contracts)
└── master_clauses.csv    # Master annotation CSV
```

Set the directory via environment variable if you use a different path:

```bash
set CUAD_DATA_DIR=C:\path\to\cuad   # Windows
export CUAD_DATA_DIR=/path/to/cuad  # Linux/macOS
```

### Running the Benchmark

```bash
# Synthetic samples — no download required, NOT official ground truth
python scripts/benchmark_cuad.py --source synthetic

# Official CUAD SQuAD JSON — small subset (5 contracts)
python scripts/benchmark_cuad.py --source squad_json --cuad-dir data/cuad --max-samples 5

# Official CUAD master CSV
python scripts/benchmark_cuad.py --source csv --cuad-dir data/cuad --max-samples 5

# Save results to JSON
python scripts/benchmark_cuad.py --source squad_json --max-samples 10 --output results/benchmark.json
```

### Python API

```python
from src.evaluation.cuad_loader import CUADLoader
from src.evaluation.evaluator import PipelineEvaluator

loader = CUADLoader(cuad_dir="data/cuad")

# Option A: synthetic test samples (no download)
samples = loader.load_synthetic_samples()

# Option B: official CUAD SQuAD JSON (download required)
samples = loader.load_from_squad_json(max_samples=10)

# Option C: official CUAD master CSV (download required)
samples = loader.load_from_csv(max_samples=10)

# Option D: HuggingFace (requires: pip install datasets)
samples = loader.load_from_huggingface(max_samples=20)

evaluator = PipelineEvaluator()
report = evaluator.evaluate_samples(samples)
d = report.to_dict()
print(d["data_source"])          # "cuad" | "synthetic" | "mixed"
print(d["real_cuad_documents"])  # number of real CUAD contracts
print(d["overall_f1"])
```

Every report carries:
- `data_source` — `"cuad"` (real CUAD data), `"synthetic"`, or `"mixed"`
- `real_cuad_documents` — exact count of real contracts evaluated
- `field_metrics` — precision/recall/F1 for each of the 10 extraction fields
- `cuad_category_metrics` — independent metrics for all 41 CUAD categories
  (categories not extracted by the pipeline show `has_extractor_coverage: false`
  and `recall: 0`; this is the honest result given the extractor's scope)

**Never compare synthetic scores to published CUAD benchmarks** — synthetic
samples are only for unit tests and development.

### CUAD Attribution & License

> Hendrycks, D., Burns, C., Chen, A., & Ball, S. (2021).
> **CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review.**
> *arXiv:2103.06268.* <https://arxiv.org/abs/2103.06268>
>
> Dataset: <https://github.com/The-Atticus-Project/CUAD>

The CUAD dataset is released under the
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
license.  You must give appropriate credit when using or distributing CUAD data.

## GitHub Setup

```bash
# From the project root
git init
git add .
git commit -m "Initial commit: Document Intelligence Pipeline"

# Create the repo on GitHub first, then:
git remote add origin https://github.com/YOUR_USERNAME/document-intelligence-pipeline.git
git branch -M main
git push -u origin main
```

The `.gitignore` excludes `data/cuad/CUAD_v1.json` (38 MB, CC BY 4.0 — download separately),
`.env`, `.playwright-cli/`, and internal planning files.

## Project Structure

```
document-intelligence-pipeline/
├── src/
│   ├── parsers/        # PDF ingestion and text extraction
│   ├── extraction/     # LLM-based field extraction + Pydantic validation
│   ├── evaluation/     # CUAD benchmarking, metrics
│   └── api/            # FastAPI backend
├── app/
│   └── streamlit_app.py
├── .streamlit/
│   └── config.toml     # Streamlit theme (required — do not delete)
├── tests/              # Pytest test suite (208 tests)
├── examples/           # Sample output JSON
├── docs/               # Architecture diagram
├── scripts/            # Benchmark CLI
├── data/cuad/          # CUAD dataset (not committed — download separately)
├── requirements.txt
├── .env.example
└── README.md
```

See [docs/architecture.md](docs/architecture.md) for design decisions.

## Technology Stack

| Component | Technology |
|-----------|-----------|
| PDF parsing | PyMuPDF 2.x |
| OCR | Tesseract (optional) |
| LLM inference | Ollama (local, CPU-compatible) |
| Validation | Pydantic v2 |
| Backend | FastAPI |
| Frontend | Streamlit |
| Evaluation dataset | CUAD |
| Testing | Pytest |

## Limitations

- Large documents (> ~12,000 chars) are truncated before the prompt
- Extraction quality depends on the Ollama model; 3B models miss some clauses
- OCR requires a system Tesseract installation
- CUAD evaluation uses token-overlap F1, not legal interpretation
