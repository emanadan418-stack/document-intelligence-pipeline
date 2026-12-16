"""
CUAD Benchmark Script
=====================
Run extraction evaluation against real CUAD data or synthetic samples.

Usage
-----
# Synthetic samples (no download required):
python scripts/benchmark_cuad.py --source synthetic

# Official CUAD SQuAD JSON (download CUAD_v1.json first):
python scripts/benchmark_cuad.py --source squad_json --cuad-dir data/cuad --max-samples 5

# Official CUAD master CSV:
python scripts/benchmark_cuad.py --source csv --cuad-dir data/cuad --max-samples 5

# HuggingFace (requires: pip install datasets):
python scripts/benchmark_cuad.py --source huggingface --max-samples 5

Dataset Setup
-------------
Download CUAD v1 from https://github.com/The-Atticus-Project/CUAD/releases and
place the files under data/cuad/:
  data/cuad/CUAD_v1.json         # SQuAD-style JSON (all 510 contracts)
  data/cuad/master_clauses.csv   # Master annotation CSV

The CUAD dataset is released under the Creative Commons CC BY 4.0 license.
See https://github.com/The-Atticus-Project/CUAD for full attribution.

Attribution
-----------
Hendrycks, D., et al. (2021). CUAD: An Expert-Annotated NLP Dataset for Legal
Contract Review. arXiv:2103.06268. https://arxiv.org/abs/2103.06268
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Allow running from project root without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.cuad_loader import CUADLoader
from src.evaluation.evaluator import PipelineEvaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s  %(name)s  %(message)s",
)
logger = logging.getLogger("benchmark_cuad")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Benchmark the extraction pipeline against CUAD annotations.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--source",
        choices=["synthetic", "squad_json", "csv", "huggingface"],
        default="synthetic",
        help="Data source to use (default: synthetic)",
    )
    p.add_argument(
        "--cuad-dir",
        default="data/cuad",
        help="Directory containing CUAD data files (default: data/cuad)",
    )
    p.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of contracts to evaluate",
    )
    p.add_argument(
        "--output",
        default=None,
        help="Write JSON report to this file (optional)",
    )
    p.add_argument(
        "--json-path",
        default=None,
        help="Explicit path to CUAD_v1.json (overrides --cuad-dir for squad_json source)",
    )
    p.add_argument(
        "--csv-path",
        default=None,
        help="Explicit path to master_clauses.csv (overrides --cuad-dir for csv source)",
    )
    return p.parse_args()


def load_samples(args: argparse.Namespace):
    loader = CUADLoader(cuad_dir=args.cuad_dir)

    if args.source == "synthetic":
        logger.info(
            "⚠  Using SYNTHETIC samples — results are NOT ground-truth CUAD benchmarks."
        )
        return loader.load_synthetic_samples()

    elif args.source == "squad_json":
        logger.info("Loading from official CUAD SQuAD JSON…")
        return loader.load_from_squad_json(
            json_path=args.json_path,
            max_samples=args.max_samples,
        )

    elif args.source == "csv":
        logger.info("Loading from CUAD master CSV…")
        return loader.load_from_csv(
            csv_path=args.csv_path,
            max_samples=args.max_samples,
        )

    elif args.source == "huggingface":
        logger.info("Loading from HuggingFace datasets…")
        max_s = args.max_samples if args.max_samples is not None else 20
        return loader.load_from_huggingface(max_samples=max_s)

    raise ValueError(f"Unknown source: {args.source}")


def print_report(report) -> None:
    d = report.to_dict()

    source_label = d["data_source"].upper()
    real_docs = d["real_cuad_documents"]
    total_docs = d["total_documents"]

    print()
    print("=" * 60)
    print(f"  CUAD Benchmark Report  [{source_label}]")
    if d["data_source"] == "synthetic":
        print("  ⚠  SYNTHETIC DATA — not official CUAD ground truth")
    elif d["data_source"] == "cuad":
        print(f"  ✓  Real CUAD documents: {real_docs}/{total_docs}")
    elif d["data_source"] == "mixed":
        print(f"  ⚠  Mixed: {real_docs} real CUAD + {total_docs - real_docs} synthetic")
    print("=" * 60)
    print(f"  Documents evaluated : {total_docs}")
    print(f"  Fields evaluated    : {d['total_fields_evaluated']}")
    print(f"  Overall Precision   : {d['overall_precision']:.4f}")
    print(f"  Overall Recall      : {d['overall_recall']:.4f}")
    print(f"  Overall F1          : {d['overall_f1']:.4f}")
    print(f"  Parse success rate  : {d['parsing_success_rate']:.4f}")
    if d["latency_stats"]:
        ls = d["latency_stats"]
        print(f"  Latency (mean/med)  : {ls['mean_seconds']}s / {ls['median_seconds']}s")
    print()
    print("  Per-field metrics:")
    print(f"  {'Field':<30} {'P':>6} {'R':>6} {'F1':>6} {'EM':>6} {'n':>5}")
    print("  " + "-" * 60)
    for m in sorted(d["field_metrics"], key=lambda x: x["f1"], reverse=True):
        print(
            f"  {m['field']:<30} "
            f"{m['precision']:>6.3f} "
            f"{m['recall']:>6.3f} "
            f"{m['f1']:>6.3f} "
            f"{m['exact_match_rate']:>6.3f} "
            f"{m['num_samples']:>5}"
        )
    # Per-CUAD-category metrics (real CUAD data only)
    if d.get("cuad_category_metrics"):
        cats = d["cuad_category_metrics"]
        covered = [c for c in cats if c["has_extractor_coverage"]]
        uncovered = [c for c in cats if not c["has_extractor_coverage"]]

        print()
        print(f"  CUAD category metrics ({len(cats)} of 41 categories with samples):")
        print(f"  {'Category':<40} {'Mapped field':<28} {'F1':>6} {'null_gt':>7} {'n':>5}")
        print("  " + "-" * 90)
        for c in sorted(cats, key=lambda x: (not x["has_extractor_coverage"], -x["f1"])):
            field_label = c["mapped_field"] or "— not extracted —"
            print(
                f"  {c['category']:<40} {field_label:<28} "
                f"{c['f1']:>6.3f} {c['null_ground_truth_rate']:>7.3f} {c['num_samples']:>5}"
            )
        if uncovered:
            print()
            print(
                f"  Note: {len(uncovered)} unmapped categories always predict null "
                f"(extractor scope is 10 fields)."
            )

    if d["errors"]:
        print()
        print(f"  Errors ({len(d['errors'])}):")
        for e in d["errors"][:5]:
            print(f"    - {e}")
        if len(d["errors"]) > 5:
            print(f"    … and {len(d['errors']) - 5} more")
    print("=" * 60)
    print()


def main() -> None:
    args = parse_args()

    samples = load_samples(args)
    if not samples:
        logger.error("No samples loaded. Exiting.")
        sys.exit(1)

    logger.info("Loaded %d samples", len(samples))

    evaluator = PipelineEvaluator()
    report = evaluator.evaluate_samples(samples)

    print_report(report)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(report.to_dict(), fh, indent=2)
        logger.info("Report written to %s", out_path)


if __name__ == "__main__":
    main()
