

import argparse
import logging
import os
import sys
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.evaluator import load_all_metrics, compare_all_models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Generate final comparison report")
    p.add_argument("--config", default="configs/config.yaml")
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    eval_cfg    = cfg.get("evaluation", {})
    reports_dir = eval_cfg.get("results_dir", "results/reports")
    plots_dir   = eval_cfg.get("plots_dir",   "results/plots")
    baseline    = eval_cfg.get("fp_baseline_model", "lenet")

    results = load_all_metrics(reports_dir)
    if not results:
        logger.error(
            "No metrics JSON files found in %s.  "
            "Run evaluate_all.py first.", reports_dir
        )
        sys.exit(1)

    df = compare_all_models(
        results=results,
        baseline_model=baseline,
        plots_dir=plots_dir,
        reports_dir=reports_dir,
    )

    # -- Save human-readable text report --------------------------------------
    report_lines = [
        "=" * 80,
        "EPILEPTIC SEIZURE DETECTION -- MODEL COMPARISON REPORT",
        "=" * 80,
        "",
        "Dataset : UCI Epileptic Seizure Recognition",
        "Task    : Binary classification (Seizure vs Non-Seizure)",
        "Input   : 178-point EEG time-series (1-D CNN)",
        "",
        "METRICS TABLE",
        "-" * 80,
        df.to_string(),
        "",
        "-" * 80,
        "NOTES",
        "  • Accuracy, Precision, Recall, F1 reported on the held-out test set.",
        "  • AUC = Area Under the ROC Curve.",
        f"  • FP reduction column compares each model's FPR against the {baseline.upper()} baseline.",
        "  • GoogleNet uses auxiliary classifiers during training (aux_loss_weight=0.3).",
        "  • Class weights are balanced to handle seizure class imbalance (~20%).",
        "=" * 80,
    ]

    txt_path = os.path.join(reports_dir, "final_report.txt")
    with open(txt_path, "w") as fh:
        fh.write("\n".join(report_lines))
    logger.info("Saved final report -> %s", txt_path)
    print("\n".join(report_lines))


if __name__ == "__main__":
    main()
