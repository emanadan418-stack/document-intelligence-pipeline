"""Streamlit frontend for the Document Intelligence Pipeline."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.parsers.pymupdf_parser import PyMuPDFParser
from src.extraction.extractor import ContractExtractor
from src.extraction.ollama_client import OllamaClient, OllamaError
from src.evaluation.cuad_loader import CUADLoader
from src.evaluation.evaluator import PipelineEvaluator

st.set_page_config(
    page_title="Clause — Document Intelligence",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Design system
# ---------------------------------------------------------------------------
st.markdown("""
<style>
/* ── Hide sidebar completely ───────────────────────────── */
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
button[data-testid="collapsedControl"] { display: none !important; }

/* ── Centered column layout ────────────────────────────── */
[data-testid="stAppViewContainer"] .main .block-container {
    max-width: 860px !important;
    padding: 0 2rem 4rem !important;
    margin: 0 auto !important;
}

/* ── Tokens ────────────────────────────────────────────── */
:root {
    --burg:       #6B1B2E;
    --burg-h:     #852336;
    --gold:       #A07830;
    --ivory:      #FAF8F4;
    --ivory-mid:  #F3EFE9;
    --ivory-dark: #EAE4DB;
    --text:       #1C1917;
    --text-mid:   #44403C;
    --text-muted: #57534E;
    --border:     #DDD6CC;
    --card:       #FFFFFF;
    --r:          8px;
    --sh:         0 1px 3px rgba(0,0,0,.07), 0 1px 2px rgba(0,0,0,.04);
    --sh-md:      0 4px 16px rgba(0,0,0,.09);
}

/* ── Font ──────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
    -webkit-font-smoothing: antialiased;
}

/* ── Tabs as top nav ───────────────────────────────────── */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 0 !important;
    border-bottom: 1px solid var(--border) !important;
    background: transparent !important;
    padding: 0 !important;
    margin-bottom: 0 !important;
}
[data-baseweb="tab"] {
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    padding: 0.65rem 1.1rem !important;
    transition: color 0.15s, border-bottom-color 0.15s !important;
}
[aria-selected="true"][data-baseweb="tab"] {
    border-bottom: 2px solid var(--burg) !important;
    font-weight: 600 !important;
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    background-color: var(--burg) !important;
    height: 2px !important;
}

/* ── Primary button ────────────────────────────────────── */
.stButton > button[kind="primary"],
.stButton > button[data-testid="baseButton-primary"] {
    background: var(--burg) !important;
    color: #FFF !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 0.5rem 1.5rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.02em !important;
    box-shadow: var(--sh) !important;
}
.stButton > button[kind="primary"]:hover { background: var(--burg-h) !important; }

/* ── Download button ───────────────────────────────────── */
[data-testid="stDownloadButton"] > button {
    background: transparent !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
}
[data-testid="stDownloadButton"] > button:hover { border-color: var(--gold) !important; color: var(--gold) !important; }

/* ── File uploader ─────────────────────────────────────── */
[data-testid="stFileUploader"] > section,
[data-testid="stFileUploadDropzone"] {
    background: var(--card) !important;
    border: 2px dashed var(--border) !important;
    border-radius: var(--r) !important;
    transition: border-color 0.2s !important;
}
[data-testid="stFileUploader"] > section:hover,
[data-testid="stFileUploadDropzone"]:hover { border-color: var(--gold) !important; }

/* ── Text inputs ───────────────────────────────────────── */
.stTextInput input {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    font-size: 0.84rem !important;
}
.stTextInput input:focus {
    border-color: var(--gold) !important;
    box-shadow: 0 0 0 2px rgba(160,120,48,.15) !important;
    outline: none !important;
}

/* ── Selectbox ─────────────────────────────────────────── */
.stSelectbox [data-baseweb="select"] > div:first-child {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    font-size: 0.84rem !important;
}

/* ── Slider ────────────────────────────────────────────── */
div[data-baseweb="slider"] div[role="slider"] { background: var(--burg) !important; border-color: var(--burg) !important; }
div[data-baseweb="slider"] > div > div:first-child { background: var(--ivory-dark) !important; }

/* ── Metric cards ──────────────────────────────────────── */
[data-testid="stMetric"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--r) !important;
    padding: 1rem 1.25rem !important;
    box-shadow: var(--sh) !important;
}
[data-testid="stMetricValue"] > div { color: var(--burg) !important; font-size: 1.5rem !important; font-weight: 700 !important; }
[data-testid="stMetricDelta"] > div { color: var(--gold) !important; font-size: 0.75rem !important; }
[data-testid="stMetricDelta"] svg { display: none !important; }

/* ── Expander ──────────────────────────────────────────── */
.streamlit-expanderHeader {
    background: transparent !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    font-size: 0.83rem !important;
    font-weight: 500 !important;
    padding: 0.55rem 0.85rem !important;
}
.streamlit-expanderHeader:hover { border-color: var(--gold) !important; }
.streamlit-expanderContent {
    border: 1px solid var(--border) !important;
    border-top: none !important;
    border-radius: 0 0 6px 6px !important;
    background: var(--card) !important;
    padding: 1rem !important;
}
[data-testid="stExpander"] { border: none !important; margin-bottom: 0.5rem !important; }

/* ── Dataframe ─────────────────────────────────────────── */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border) !important;
    border-radius: var(--r) !important;
    box-shadow: var(--sh) !important;
}

/* ── Alerts / spinner / misc ───────────────────────────── */
[data-testid="stAlert"] { border-radius: 6px !important; font-size: 0.83rem !important; }
[data-testid="stSpinner"] > div { border-top-color: var(--burg) !important; }
hr { border-color: var(--border) !important; margin: 2rem 0 !important; }
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--ivory); }
::-webkit-scrollbar-thumb { background: var(--ivory-dark); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# HTML helpers
# ---------------------------------------------------------------------------
def _h(text: object) -> str:
    if text is None:
        return ""
    return (
        str(text)
        .replace("&", "&amp;").replace("<", "&lt;")
        .replace(">", "&gt;").replace('"', "&quot;")
    )


def _field_card(label: str, value: str | None, evidence: str | None, page: int | None) -> str:
    if value:
        value_html = f'<div style="color:#1C1917;font-weight:500;font-size:0.9rem;line-height:1.5;">{_h(value)}</div>'
        dot = "#6B1B2E"
        ev_html = ""
        if evidence:
            short = evidence[:120] + ("…" if len(evidence) > 120 else "")
            ev_html = f'<div style="margin-top:0.3rem;color:#78716C;font-size:0.75rem;font-style:italic;line-height:1.4;">{_h(short)}</div>'
        page_html = f'<span style="font-size:0.68rem;color:#A07830;margin-left:0.5rem;">p.{page}</span>' if page else ""
    else:
        value_html = '<div style="color:#C8C3BC;font-size:0.84rem;font-style:italic;">Not found</div>'
        dot, ev_html, page_html = "#E8E2D9", "", ""

    return f"""
<div style="background:#fff;border:1px solid #DDD6CC;border-radius:7px;
            padding:0.75rem 1rem;margin-bottom:0.4rem;box-shadow:0 1px 2px rgba(0,0,0,.04);">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.3rem;">
    <span style="font-size:0.67rem;text-transform:uppercase;letter-spacing:0.08em;
                 color:#57534E;font-weight:600;">{_h(label)}{page_html}</span>
    <div style="width:6px;height:6px;border-radius:50%;background:{dot};flex-shrink:0;"></div>
  </div>
  {value_html}{ev_html}
</div>"""


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "extraction_result" not in st.session_state:
    st.session_state.extraction_result = None
if "parsed_doc" not in st.session_state:
    st.session_state.parsed_doc = None
if "extraction_filename" not in st.session_state:
    st.session_state.extraction_filename = None


# ---------------------------------------------------------------------------
# Brand header
# ---------------------------------------------------------------------------
st.markdown("""
<div style="display:flex;justify-content:space-between;align-items:flex-end;
            padding:2rem 0 1.25rem;border-bottom:1px solid #DDD6CC;">
  <div>
    <div style="font-size:1.45rem;font-weight:800;color:#6B1B2E;
                letter-spacing:-0.03em;line-height:1;">Clause</div>
    <div style="font-size:0.62rem;color:#A07830;letter-spacing:0.14em;
                text-transform:uppercase;margin-top:3px;">Document Intelligence</div>
  </div>
  <div style="font-size:0.75rem;color:#57534E;">
    Open-source · Local LLM · CUAD-benchmarked
  </div>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Settings (collapsed by default) + client init
# ---------------------------------------------------------------------------
with st.expander("Model settings", expanded=False):
    _col_url, _col_model = st.columns(2)
    with _col_url:
        ollama_url = st.text_input(
            "Ollama URL", value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        )
    with _col_model:
        ollama_model = st.text_input(
            "Model", value=os.getenv("OLLAMA_MODEL", "llama3.2:3b")
        )

client = OllamaClient(base_url=ollama_url, model=ollama_model)
extractor = ContractExtractor(client=client)

_connected = client.is_available()
_sc, _sb, _st, _slc = (
    ("#38A169", "#F0FFF4", "#C6F6D5", "#276749")
    if _connected else
    ("#E53E3E", "#FFF5F5", "#FED7D7", "#C53030")
)
st.markdown(f"""
<div style="display:flex;align-items:center;gap:0.5rem;padding:0.4rem 0.75rem;
            background:{_sb};border:1px solid {_st};border-radius:5px;
            margin:0.75rem 0 1.75rem;width:fit-content;">
  <div style="width:7px;height:7px;border-radius:50%;background:{_sc};"></div>
  <span style="font-size:0.76rem;color:{_slc};font-weight:500;">
    Ollama {"connected" if _connected else "unavailable"} &mdash; {_h(ollama_model)}
  </span>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Navigation tabs
# ---------------------------------------------------------------------------
tab_extract, tab_eval, tab_about = st.tabs(["Extract", "Evaluate", "About"])


# ---------------------------------------------------------------------------
# Tab 1 — Extract
# ---------------------------------------------------------------------------
with tab_extract:

    # ── Hero ──────────────────────────────────────────────────────────────
    st.markdown("""
<div style="padding:3rem 0 2.25rem;">
  <p style="font-size:0.72rem;text-transform:uppercase;letter-spacing:0.12em;
            color:#A07830;font-weight:600;margin:0 0 0.9rem;">
    Contract field extraction
  </p>
  <h1 style="font-size:2.6rem;font-weight:800;color:#1C1917;line-height:1.1;
             letter-spacing:-0.035em;margin:0 0 1.1rem;">
    Turn legal PDFs into<br>structured data.
  </h1>
  <p style="font-size:1rem;color:#44403C;line-height:1.7;max-width:540px;margin:0;">
    Upload any contract and extract ten annotated fields — parties, dates,
    governing law, liability caps and more — using a local language model.
    Nothing leaves your machine.
  </p>
</div>
""", unsafe_allow_html=True)

    # ── Upload ─────────────────────────────────────────────────────────────
    uploaded_file = st.file_uploader(
        "Upload contract PDF",
        type=["pdf"],
        accept_multiple_files=False,
        help="Supported format: PDF. Maximum recommended size: 50 MB.",
        label_visibility="collapsed",
    )

    if uploaded_file is None:
        # ── Feature strip (shown when no file is uploaded) ─────────────────
        st.markdown("""
<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:1px;
            background:#DDD6CC;border:1px solid #DDD6CC;border-radius:9px;
            overflow:hidden;margin-top:2.25rem;">
  <div style="background:#fff;padding:1.5rem 1.75rem;">
    <div style="font-size:2rem;font-weight:800;color:#6B1B2E;
                letter-spacing:-0.03em;margin-bottom:0.35rem;">10</div>
    <div style="font-size:0.83rem;font-weight:600;color:#1C1917;margin-bottom:0.3rem;">
      Fields per contract
    </div>
    <div style="font-size:0.76rem;color:#57534E;line-height:1.55;">
      Title, parties, effective date, expiration, governing law,
      renewal, notice, payment, liability, confidentiality.
    </div>
  </div>
  <div style="background:#fff;padding:1.5rem 1.75rem;">
    <div style="font-size:2rem;font-weight:800;color:#6B1B2E;
                letter-spacing:-0.03em;margin-bottom:0.35rem;">100%</div>
    <div style="font-size:0.83rem;font-weight:600;color:#1C1917;margin-bottom:0.3rem;">
      Local inference
    </div>
    <div style="font-size:0.76rem;color:#57534E;line-height:1.55;">
      Runs on Ollama. No API keys, no cloud calls,
      no data exposure. Works offline.
    </div>
  </div>
  <div style="background:#fff;padding:1.5rem 1.75rem;">
    <div style="font-size:2rem;font-weight:800;color:#6B1B2E;
                letter-spacing:-0.03em;margin-bottom:0.35rem;">510</div>
    <div style="font-size:0.83rem;font-weight:600;color:#1C1917;margin-bottom:0.3rem;">
      CUAD contracts
    </div>
    <div style="font-size:0.76rem;color:#57534E;line-height:1.55;">
      Benchmarked against expert-annotated CUAD v1 —
      41 clause categories, CC&nbsp;BY&nbsp;4.0.
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

    else:
        # ── Parse document ─────────────────────────────────────────────────
        file_bytes = uploaded_file.read()

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        parser = PyMuPDFParser()
        parsed = parser.parse(tmp_path)
        os.unlink(tmp_path)

        st.session_state.parsed_doc = parsed

        if not parsed.success:
            st.error(f"Parsing failed: {'; '.join(parsed.errors)}")
        else:
            is_scanned = parsed.metadata.get("is_scanned", False)

            # ── Document info card ─────────────────────────────────────────
            st.markdown(f"""
<div style="background:#fff;border:1px solid #DDD6CC;border-radius:8px;
            padding:1.1rem 1.5rem;margin:1.5rem 0 1.25rem;
            box-shadow:0 1px 3px rgba(0,0,0,.05);">
  <div style="display:flex;justify-content:space-between;align-items:center;">
    <div>
      <div style="font-size:0.65rem;text-transform:uppercase;letter-spacing:0.08em;
                  color:#57534E;font-weight:600;margin-bottom:0.3rem;">Document</div>
      <div style="font-weight:600;color:#1C1917;font-size:0.92rem;
                  max-width:400px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
        {_h(uploaded_file.name)}
      </div>
    </div>
    <div style="display:flex;gap:2.25rem;">
      <div>
        <div style="font-size:0.62rem;text-transform:uppercase;color:#57534E;font-weight:600;">Size</div>
        <div style="font-weight:500;color:#1C1917;font-size:0.88rem;margin-top:2px;">{len(file_bytes)/1024:.1f} KB</div>
      </div>
      <div>
        <div style="font-size:0.62rem;text-transform:uppercase;color:#57534E;font-weight:600;">Pages</div>
        <div style="font-weight:500;color:#1C1917;font-size:0.88rem;margin-top:2px;">{parsed.total_pages}</div>
      </div>
      <div>
        <div style="font-size:0.62rem;text-transform:uppercase;color:#57534E;font-weight:600;">Words</div>
        <div style="font-weight:500;color:#1C1917;font-size:0.88rem;margin-top:2px;">{parsed.total_words:,}</div>
      </div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

            if is_scanned:
                st.warning(
                    "Scanned PDF detected. Text extraction may be incomplete. "
                    "Install Tesseract for OCR support."
                )

            # ── Extract button ─────────────────────────────────────────────
            if st.button("Extract Contract Fields", type="primary"):
                if not client.is_available():
                    st.error("Ollama unavailable. Start the server and reload.")
                else:
                    with st.spinner("Extracting fields — this may take a moment…"):
                        result = extractor.extract(parsed)
                    st.session_state.extraction_result = result
                    st.session_state.extraction_filename = uploaded_file.name

            result = st.session_state.extraction_result
            # Only show results for the currently uploaded file.
            # Comparing by filename (not temp path) means results persist across reruns.
            if result is not None and st.session_state.extraction_filename == uploaded_file.name:
                if result.success and result.extraction:
                    FIELD_LABELS = {
                        "contract_title":              "Contract Title",
                        "effective_date":              "Effective Date",
                        "expiration_date":             "Expiration Date",
                        "parties":                     "Contracting Parties",
                        "governing_law":               "Governing Law",
                        "renewal_terms":               "Renewal Terms",
                        "notice_period":               "Notice Period",
                        "payment_terms":               "Payment Terms",
                        "liability_limitations":       "Liability Limitations",
                        "confidentiality_obligations": "Confidentiality",
                    }
                    items = list(FIELD_LABELS.items())
                    populated = sum(
                        1 for fname, _ in items
                        if getattr(result.extraction, fname, None)
                        and getattr(result.extraction, fname).value
                    )

                    # Summary row
                    mc1, mc2, mc3 = st.columns(3)
                    mc1.metric("Fields extracted", f"{populated}/10", delta=f"{populated/10*100:.0f}%")
                    mc2.metric("Parse success", "Yes")
                    if result.latency_seconds:
                        mc3.metric("Extraction time", f"{result.latency_seconds:.1f}s")

                    # Field cards
                    st.markdown(
                        '<p style="font-size:0.68rem;text-transform:uppercase;'
                        'letter-spacing:0.09em;color:#57534E;font-weight:600;'
                        'margin:1.5rem 0 0.5rem;">Extracted fields</p>',
                        unsafe_allow_html=True,
                    )
                    left_items, right_items = items[:5], items[5:]
                    col_l, col_r = st.columns(2, gap="medium")
                    with col_l:
                        for fname, label in left_items:
                            fld = getattr(result.extraction, fname, None)
                            st.markdown(
                                _field_card(label, fld.value if fld else None,
                                            fld.evidence if fld else None,
                                            fld.page_number if fld else None),
                                unsafe_allow_html=True,
                            )
                    with col_r:
                        for fname, label in right_items:
                            fld = getattr(result.extraction, fname, None)
                            st.markdown(
                                _field_card(label, fld.value if fld else None,
                                            fld.evidence if fld else None,
                                            fld.page_number if fld else None),
                                unsafe_allow_html=True,
                            )

                    json_str = json.dumps(
                        result.extraction.model_dump(), indent=2, ensure_ascii=False
                    )
                    st.download_button(
                        "Download JSON",
                        data=json_str,
                        file_name="extraction_result.json",
                        mime="application/json",
                    )

                elif result is not None and not result.success:
                    st.error(
                        "Extraction failed: " + "; ".join(result.validation_errors or [])
                    )

            # ── Document text preview ──────────────────────────────────────
            with st.expander("Document Text Preview"):
                if parsed.pages:
                    for page in parsed.pages[:3]:
                        st.caption(f"Page {page.page_number}")
                        st.text(page.text[:2000] if page.text else "(blank)")
                    if parsed.total_pages > 3:
                        st.caption(f"… {parsed.total_pages - 3} more pages not shown")
                else:
                    st.markdown(
                        '<span style="color:#78716C;font-size:0.84rem;">No text to preview.</span>',
                        unsafe_allow_html=True,
                    )


# ---------------------------------------------------------------------------
# Tab 2 — Evaluate
# ---------------------------------------------------------------------------
with tab_eval:

    st.markdown("""
<div style="padding:3rem 0 2.25rem;">
  <p style="font-size:0.72rem;text-transform:uppercase;letter-spacing:0.12em;
            color:#A07830;font-weight:600;margin:0 0 0.9rem;">
    Benchmarking
  </p>
  <h1 style="font-size:2.6rem;font-weight:800;color:#1C1917;line-height:1.1;
             letter-spacing:-0.035em;margin:0 0 1.1rem;">
    Measure extraction<br>performance.
  </h1>
  <p style="font-size:1rem;color:#44403C;line-height:1.7;max-width:540px;margin:0;">
    Run precision, recall and F1 evaluation across all ten fields using
    built-in synthetic samples or the expert-annotated CUAD dataset.
  </p>
</div>
""", unsafe_allow_html=True)

    eval_mode = st.selectbox(
        "Dataset", ["Synthetic samples (built-in)", "CUAD subset (HuggingFace)"]
    )
    max_docs = st.slider("Max documents to evaluate", 1, 20, 2)

    if st.button("Run Evaluation", type="primary"):
        loader = CUADLoader()
        evaluator = PipelineEvaluator(extractor=extractor)

        if not client.is_available():
            st.error("Ollama not available — cannot run evaluation.")
        else:
            with st.spinner("Running evaluation…"):
                if eval_mode.startswith("Synthetic"):
                    samples = loader.load_synthetic_samples()
                else:
                    try:
                        samples = loader.load_from_huggingface(max_samples=max_docs)
                    except ImportError:
                        st.error("Install 'datasets': `pip install datasets`")
                        st.stop()
                report = evaluator.evaluate_samples(samples, max_samples=max_docs)

            col_p, col_r, col_f, col_d = st.columns(4)
            col_p.metric("Precision", f"{report.overall_precision:.3f}")
            col_r.metric("Recall",    f"{report.overall_recall:.3f}")
            col_f.metric("F1",        f"{report.overall_f1:.3f}")
            col_d.metric("Documents", report.total_documents)

            if report.latency_stats:
                st.caption(
                    f"Mean latency: {report.latency_stats.get('mean_seconds', 0):.1f}s  ·  "
                    f"Median: {report.latency_stats.get('median_seconds', 0):.1f}s"
                )

            if report.field_metrics:
                st.markdown(
                    '<p style="font-size:0.68rem;text-transform:uppercase;'
                    'letter-spacing:0.09em;color:#57534E;font-weight:600;'
                    'margin:1.5rem 0 0.5rem;">Field-level performance</p>',
                    unsafe_allow_html=True,
                )
                import pandas as pd
                rows = [
                    {
                        "Field":          m.field_name,
                        "Precision":      f"{m.precision:.3f}",
                        "Recall":         f"{m.recall:.3f}",
                        "F1":             f"{m.f1:.3f}",
                        "Exact Match":    f"{m.exact_match_rate:.3f}",
                        "Null Pred %":    f"{m.null_prediction_rate*100:.0f}%",
                        "CUAD Evaluable": "Yes" if m.cuad_evaluable else "—",
                    }
                    for m in report.field_metrics
                ]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            if report.errors:
                with st.expander(f"Errors ({len(report.errors)})"):
                    for e in report.errors:
                        st.markdown(
                            f'<span style="color:#C53030;font-size:0.82rem;">{_h(e)}</span>',
                            unsafe_allow_html=True,
                        )

            st.download_button(
                "Download Report JSON",
                data=json.dumps(report.to_dict(), indent=2),
                file_name="evaluation_report.json",
                mime="application/json",
            )


# ---------------------------------------------------------------------------
# Tab 3 — About
# ---------------------------------------------------------------------------
with tab_about:

    st.markdown("""
<div style="padding:3rem 0 2.25rem;">
  <p style="font-size:0.72rem;text-transform:uppercase;letter-spacing:0.12em;
            color:#A07830;font-weight:600;margin:0 0 0.9rem;">
    Open source
  </p>
  <h1 style="font-size:2.6rem;font-weight:800;color:#1C1917;line-height:1.1;
             letter-spacing:-0.035em;margin:0 0 1.1rem;">
    Built to run locally.<br>Designed to be audited.
  </h1>
  <p style="font-size:1rem;color:#44403C;line-height:1.7;max-width:540px;margin:0;">
    Clause is a contract intelligence pipeline built on open-source components.
    No data leaves your machine. No proprietary models. No API keys.
  </p>
</div>
""", unsafe_allow_html=True)

    col_about, col_run = st.columns([3, 2], gap="large")

    with col_about:
        st.markdown("""
<div style="margin-bottom:2rem;">
  <h2 style="font-size:0.72rem;font-weight:700;color:#57534E;margin:0 0 1rem;
             text-transform:uppercase;letter-spacing:0.1em;">Stack</h2>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.5rem;">
    <div style="background:#fff;border:1px solid #DDD6CC;border-radius:7px;padding:0.9rem 1rem;">
      <div style="font-weight:600;color:#1C1917;font-size:0.88rem;margin-bottom:0.2rem;">PyMuPDF</div>
      <div style="color:#57534E;font-size:0.76rem;">Native PDF text extraction</div>
    </div>
    <div style="background:#fff;border:1px solid #DDD6CC;border-radius:7px;padding:0.9rem 1rem;">
      <div style="font-weight:600;color:#1C1917;font-size:0.88rem;margin-bottom:0.2rem;">Ollama</div>
      <div style="color:#57534E;font-size:0.76rem;">Local LLM inference</div>
    </div>
    <div style="background:#fff;border:1px solid #DDD6CC;border-radius:7px;padding:0.9rem 1rem;">
      <div style="font-weight:600;color:#1C1917;font-size:0.88rem;margin-bottom:0.2rem;">Pydantic</div>
      <div style="color:#57534E;font-size:0.76rem;">Schema validation</div>
    </div>
    <div style="background:#fff;border:1px solid #DDD6CC;border-radius:7px;padding:0.9rem 1rem;">
      <div style="font-weight:600;color:#1C1917;font-size:0.88rem;margin-bottom:0.2rem;">FastAPI</div>
      <div style="color:#57534E;font-size:0.76rem;">REST API backend</div>
    </div>
    <div style="background:#fff;border:1px solid #DDD6CC;border-radius:7px;padding:0.9rem 1rem;">
      <div style="font-weight:600;color:#1C1917;font-size:0.88rem;margin-bottom:0.2rem;">CUAD</div>
      <div style="color:#57534E;font-size:0.76rem;">Benchmark dataset · CC BY 4.0</div>
    </div>
    <div style="background:#fff;border:1px solid #DDD6CC;border-radius:7px;padding:0.9rem 1rem;">
      <div style="font-weight:600;color:#1C1917;font-size:0.88rem;margin-bottom:0.2rem;">Streamlit</div>
      <div style="color:#57534E;font-size:0.76rem;">This interface</div>
    </div>
  </div>
</div>

<div>
  <h2 style="font-size:0.72rem;font-weight:700;color:#57534E;margin:0 0 0.75rem;
             text-transform:uppercase;letter-spacing:0.1em;">Pipeline</h2>
  <div style="background:#fff;border:1px solid #DDD6CC;border-radius:7px;
              padding:1rem 1.25rem;font-family:monospace;font-size:0.77rem;
              color:#44403C;line-height:2;">
    PDF Upload → PyMuPDF Parser → Normalised Text<br>
    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; → Ollama LLM Prompt → Raw JSON<br>
    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; → Pydantic Validation → ExtractionResult<br>
    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; → Streamlit UI / JSON Download
  </div>
</div>
""", unsafe_allow_html=True)

    with col_run:
        st.markdown("""
<h2 style="font-size:0.72rem;font-weight:700;color:#57534E;margin:0 0 1rem;
           text-transform:uppercase;letter-spacing:0.1em;">Run locally</h2>

<div style="background:#fff;border:1px solid #DDD6CC;border-radius:7px;
            padding:1rem 1.25rem;margin-bottom:0.75rem;">
  <div style="font-size:0.65rem;text-transform:uppercase;letter-spacing:0.08em;
              color:#57534E;font-weight:600;margin-bottom:0.5rem;">1 · Start Ollama</div>
  <code style="font-size:0.78rem;color:#6B1B2E;background:#FDF8F2;
               border-radius:4px;padding:2px 6px;">ollama pull llama3.2:3b</code>
</div>

<div style="background:#fff;border:1px solid #DDD6CC;border-radius:7px;
            padding:1rem 1.25rem;margin-bottom:0.75rem;">
  <div style="font-size:0.65rem;text-transform:uppercase;letter-spacing:0.08em;
              color:#57534E;font-weight:600;margin-bottom:0.5rem;">2 · Run the app</div>
  <code style="font-size:0.78rem;color:#6B1B2E;background:#FDF8F2;
               border-radius:4px;padding:2px 6px;">streamlit run app/streamlit_app.py</code>
</div>

<div style="background:#fff;border:1px solid #DDD6CC;border-radius:7px;
            padding:1rem 1.25rem;margin-bottom:0.75rem;">
  <div style="font-size:0.65rem;text-transform:uppercase;letter-spacing:0.08em;
              color:#57534E;font-weight:600;margin-bottom:0.5rem;">3 · REST API (optional)</div>
  <code style="font-size:0.78rem;color:#6B1B2E;background:#FDF8F2;
               border-radius:4px;padding:2px 6px;">uvicorn src.api.main:app --reload</code>
</div>

<div style="background:#fff;border:1px solid #DDD6CC;border-radius:7px;padding:1rem 1.25rem;">
  <div style="font-size:0.65rem;text-transform:uppercase;letter-spacing:0.08em;
              color:#57534E;font-weight:600;margin-bottom:0.5rem;">Benchmark</div>
  <code style="font-size:0.76rem;color:#6B1B2E;background:#FDF8F2;
               border-radius:4px;padding:2px 6px;display:block;line-height:1.9;">
    python scripts/benchmark_cuad.py \\<br>
    &nbsp;&nbsp;--source squad_json \\<br>
    &nbsp;&nbsp;--max-samples 5
  </code>
</div>
""", unsafe_allow_html=True)
