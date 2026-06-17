

import argparse
import logging
import os
import sys
import yaml
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing.data_loader  import load_and_prepare_data
from src.preprocessing.preprocessor import preprocess
from src.models                      import get_model
from src.training.trainer            import set_global_seed, train_model
from src.training.hyperparameter_tuning import run_hyperparameter_search

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("results/train_all.log", mode="a"),
    ],
)
logger = logging.getLogger(__name__)

ALL_MODELS = ["lenet", "alexnet", "resnet", "googlenet"]


def parse_args():
    p = argparse.ArgumentParser(description="Train epileptic seizure detection CNNs")
    p.add_argument("--config",  default="configs/config.yaml")
    p.add_argument("--models",  nargs="+", default=ALL_MODELS,
                   choices=ALL_MODELS, help="Which models to train")
    p.add_argument("--tune",    action="store_true",
                   help="Run hyperparameter search for GoogleNet before training")
    p.add_argument("--seed",    type=int, default=None,
                   help="Override random seed")
    return p.parse_args()


def load_config(path: str) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def main():
    args = parse_args()
    cfg  = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg.get("seed", 42)

    # -- Seed -----------------------------------------------------------------
    set_global_seed(seed)

    os.makedirs("results/models", exist_ok=True)
    os.makedirs("results/logs",   exist_ok=True)

    # -- Data -----------------------------------------------------------------
    cfg["data"]["seed"] = seed
    logger.info("Loading and preprocessing data ...")
    splits    = load_and_prepare_data(cfg["data"])
    processed = preprocess(splits, cfg["preprocessing"], seed=seed)

    X_train = processed["X_train"]
    y_train = processed["y_train"]
    X_val   = processed["X_val"]
    y_val   = processed["y_val"]

    input_length = X_train.shape[1]
    num_classes  = cfg["data"].get("num_classes", 2)

    logger.info("Input shape: %s | Num classes: %d", X_train.shape, num_classes)

    # -- Optional: HP tuning for GoogleNet ------------------------------------
    tuned_googlenet_params = None
    if args.tune and "googlenet" in args.models:
        logger.info("Running hyperparameter search for GoogLeNet ...")
        tuned_googlenet_params = run_hyperparameter_search(
            X_train, y_train, X_val, y_val,
            cfg=cfg["hyperparameter_tuning"],
            data_cfg=cfg["data"],
        )
        logger.info("Best HP for GoogLeNet: %s", tuned_googlenet_params)

        # Persist best params
        hp_path = "results/googlenet_best_hps.json"
        with open(hp_path, "w") as fh:
            json.dump(tuned_googlenet_params, fh, indent=2)
        logger.info("Saved best HPs -> %s", hp_path)

    # -- Train each model ------------------------------------------------------
    for model_name in args.models:
        logger.info("\n%s\nTraining: %s\n%s",
                    "=" * 60, model_name.upper(), "=" * 60)

        model_cfg = cfg["models"].get(model_name, {})

        # Build model kwargs
        build_kwargs = dict(
            input_length=input_length,
            num_classes=num_classes,
            learning_rate=model_cfg.get("learning_rate", 1e-3),
            dropout_rate=model_cfg.get("dropout_rate",   0.3),
        )

        if model_name == "resnet":
            build_kwargs["num_blocks"] = model_cfg.get("num_blocks", [2, 2, 2])

        if model_name == "googlenet":
            if tuned_googlenet_params:
                build_kwargs["learning_rate"]        = tuned_googlenet_params["learning_rate"]
                build_kwargs["dropout_rate"]         = tuned_googlenet_params["dropout_rate"]
                build_kwargs["num_inception_blocks"] = tuned_googlenet_params["num_inception_blocks"]
                model_cfg["batch_size"] = tuned_googlenet_params.get(
                    "batch_size", model_cfg.get("batch_size", 32)
                )
            else:
                build_kwargs["num_inception_blocks"] = model_cfg.get(
                    "num_inception_blocks", 4
                )
            build_kwargs["aux_loss_weight"] = model_cfg.get("aux_loss_weight", 0.3)

        model = get_model(model_name, **build_kwargs)
        model.summary(print_fn=logger.info)

        history = train_model(
            model=model,
            model_name=model_name,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            training_cfg=cfg["training"],
            model_cfg=model_cfg,
            results_dir="results",
        )

        logger.info("Finished training %s.", model_name.upper())

    logger.info("\nAll models trained. Checkpoints in results/models/")
    logger.info("Run  python scripts/evaluate_all.py  to generate evaluation reports.")


if __name__ == "__main__":
    main()
