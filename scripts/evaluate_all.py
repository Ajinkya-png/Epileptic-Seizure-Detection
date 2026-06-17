
import argparse
import logging
import os
import sys
import json
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing.data_loader     import load_and_prepare_data
from src.preprocessing.preprocessor    import preprocess
from src.training.trainer              import set_global_seed, load_best_model
from src.evaluation.evaluator          import (
    evaluate_model, plot_training_history,
    compare_all_models, save_metrics,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("results/evaluate_all.log", mode="a"),
    ],
)
logger = logging.getLogger(__name__)

ALL_MODELS = ["lenet", "alexnet", "resnet", "googlenet"]


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate all trained CNN models")
    p.add_argument("--config",  default="configs/config.yaml")
    p.add_argument("--models",  nargs="+", default=ALL_MODELS,
                   choices=ALL_MODELS)
    p.add_argument("--seed",    type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    seed = args.seed if args.seed is not None else cfg.get("seed", 42)
    set_global_seed(seed)

    eval_cfg = cfg.get("evaluation", {})
    reports_dir  = eval_cfg.get("results_dir", "results/reports")
    plots_dir    = eval_cfg.get("plots_dir",   "results/plots")
    baseline_mdl = eval_cfg.get("fp_baseline_model", "lenet")
    class_names  = cfg["data"].get("class_names", ["Non-Seizure", "Seizure"])

    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(plots_dir,   exist_ok=True)

    # -- Prepare test data ----------------------------------------------------
    cfg["data"]["seed"] = seed
    logger.info("Loading test data ...")
    splits    = load_and_prepare_data(cfg["data"])
    processed = preprocess(splits, cfg["preprocessing"], seed=seed)
    X_test    = processed["X_test"]
    y_test    = processed["y_test"]
    logger.info("Test set shape: %s", X_test.shape)

    # -- Evaluate each model ---------------------------------------------------
    all_results = []
    for model_name in args.models:
        ckpt_dir = cfg["training"].get("checkpoint_dir", "results/models")
        ckpt_path = os.path.join(ckpt_dir, f"{model_name}_best.keras")

        if not os.path.exists(ckpt_path):
            logger.warning("Checkpoint not found for %s -- skipping.", model_name)
            continue

        logger.info("Evaluating %s ...", model_name.upper())
        model = load_best_model(model_name, ckpt_dir)

        metrics = evaluate_model(
            model=model,
            model_name=model_name,
            X_test=X_test,
            y_test=y_test,
            plots_dir=plots_dir,
            class_names=class_names,
        )
        save_metrics(metrics, model_name, reports_dir)
        all_results.append(metrics)

        # Training history plot
        log_dir = cfg["training"].get("log_dir", "results/logs")
        hist_path = os.path.join(log_dir, f"{model_name}_history.json")
        if os.path.exists(hist_path):
            with open(hist_path) as fh:
                history = json.load(fh)
            plot_training_history(history, model_name, plots_dir)

    # -- Comparison report -----------------------------------------------------
    if len(all_results) >= 2:
        df = compare_all_models(
            results=all_results,
            baseline_model=baseline_mdl,
            plots_dir=plots_dir,
            reports_dir=reports_dir,
        )

        # Highlight FP reduction
        if baseline_mdl in df.index and "googlenet" in df.index:
            baseline_fpr = df.loc[baseline_mdl,  "false_positive_rate"]
            gnet_fpr     = df.loc["googlenet", "false_positive_rate"]
            reduction    = (baseline_fpr - gnet_fpr) / (baseline_fpr + 1e-9) * 100
            logger.info(
                "GoogLeNet reduces FPR vs %s baseline by %.1f%%",
                baseline_mdl.upper(), reduction,
            )
            if reduction >= 18.0:
                logger.info("Target met: FP reduction ≥ 18%% achieved.")
            else:
                logger.warning(
                    "FP reduction target not yet met (%.1f%% < 18%%). "
                    "Consider running with --tune flag.", reduction
                )
    else:
        logger.warning("Need at least 2 models evaluated for comparison report.")

    logger.info("Evaluation complete. Results in %s | %s", reports_dir, plots_dir)


if __name__ == "__main__":
    main()
