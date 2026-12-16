# Architecture

## Overview

```
PDF Upload
   │
   ▼
┌──────────────┐
│  Validation  │  File type, size, corruption check
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  Parser      │  PyMuPDF (native text) or OCR (Tesseract, optional)
└──────┬───────┘
       │  ParsedDocument (pages + text + metadata)
       ▼
┌──────────────┐
│  Normaliser  │  Unicode, whitespace, ligature cleaning
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  Extractor   │  Builds prompt → calls Ollama → parses JSON
└──────┬───────┘
       │  Raw JSON response
       ▼
┌──────────────┐
│  Pydantic    │  ContractExtraction schema validation
│  Validator   │  Retry on failure (up to 2 retries)
└──────┬───────┘
       │  ExtractionResult
       ▼
┌──────────────┐
│  Results     │  JSON download / Streamlit dashboard
│  Storage     │  FastAPI /extract endpoint
└──────────────┘
```

## Evaluation Pipeline

```
CUAD Dataset (HuggingFace) or Synthetic Samples
   │
   ▼
CUADLoader  →  list[CUADSample]
   │
   ▼
PipelineEvaluator.evaluate_samples()
   │  For each sample:
   │   text → ParsedDocument → ContractExtractor → ExtractionResult
   │   ExtractionResult.extraction vs CUADSample.annotations
   ▼
metrics.precision_recall_f1()   ← token-overlap F1 (SQuAD-style)
metrics.field_level_metrics()
   │
   ▼
EvaluationReport  →  JSON download / Streamlit table
```

## Module Map

| Module | Responsibility |
|--------|---------------|
| `src/parsers/base.py` | Abstract parser, `ParsedDocument`, `DocumentPage` |
| `src/parsers/pymupdf_parser.py` | PyMuPDF text extraction |
| `src/parsers/ocr_parser.py` | Tesseract OCR (optional) |
| `src/parsers/utils.py` | Text normalisation utilities |
| `src/extraction/models.py` | Pydantic schemas (`ContractExtraction`, `ExtractedField`) |
| `src/extraction/prompts.py` | Prompt templates |
| `src/extraction/ollama_client.py` | Ollama HTTP client (replaceable) |
| `src/extraction/extractor.py` | Orchestration: parse→prompt→validate |
| `src/evaluation/metrics.py` | Precision/recall/F1, token-overlap F1 |
| `src/evaluation/cuad_loader.py` | CUAD dataset loading (HuggingFace + local) |
| `src/evaluation/evaluator.py` | End-to-end evaluation pipeline |
| `src/api/main.py` | FastAPI REST API |
| `app/streamlit_app.py` | Streamlit dashboard |

## Key Design Decisions

### Replacing the LLM
Swap `OllamaClient` for any class that exposes `.generate(prompt, system) -> str`
and `.is_available() -> bool`. Pass it to `ContractExtractor(client=your_client)`.

### Null-first extraction
The prompt explicitly instructs the model to return `null` (not a string) when
information is absent. The `empty_string_to_none` Pydantic validator converts
common null-string representations. The evaluation metrics treat correct
null-for-null predictions separately from true positive/false positive counts.

### Retry logic
On JSON parse failure or Pydantic validation error, the extractor rebuilds the
prompt with the error details and retries up to 2 times. This handles models
that add markdown code fences or preamble text.

### Token-overlap F1 (SQuAD-style)
Exact string matching is too strict for contract text with synonymous phrasings
("30 days" vs "thirty (30) days"). Token-overlap F1 at threshold ≥ 0.5 allows
partial credit while rejecting completely wrong answers.

## Limitations

- LLM quality depends entirely on the Ollama model chosen. Smaller models
  (3B parameters) will miss nuanced clauses. Use `llama3.1:8b` or larger for
  better recall.
- Context window: documents > ~12,000 characters are truncated before the prompt.
  Long contracts may lose clauses in later pages.
- OCR requires a system Tesseract installation. Install via:
  `winget install UB-Mannheim.TesseractOCR` (Windows) or
  `apt install tesseract-ocr` (Linux).
- CUAD evaluation uses token-overlap F1, not exact legal interpretation.
  Scores are indicative, not legally definitive.
