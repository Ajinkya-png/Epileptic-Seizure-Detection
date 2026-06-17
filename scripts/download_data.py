

import argparse
import logging
import sys
import os

# Allow imports from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
from src.preprocessing.data_loader import download_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)


def main():
    parser = argparse.ArgumentParser(description="Download EEG seizure dataset")
    parser.add_argument("--config", default="configs/config.yaml",
                        help="Path to config YAML")
    args = parser.parse_args()

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    data_cfg = cfg["data"]
    download_dataset(data_cfg["url"], data_cfg["raw_path"])
    print(f"\nDataset ready at: {data_cfg['raw_path']}")


if __name__ == "__main__":
    main()
