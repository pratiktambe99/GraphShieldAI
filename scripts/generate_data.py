"""Generate the GraphShield AI synthetic dataset.

Usage (from the repository root):
    python scripts/generate_data.py --config configs/dev.json --output data/generated
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from graphshield.common.logging import configure_logging
from graphshield.data.config import load_config
from graphshield.data.generator import generate_dataset


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Generate synthetic banking data for GraphShield AI.")
    parser.add_argument("--config", default="configs/dev.json", help="Path to a JSON configuration file.")
    parser.add_argument("--output", default="data/generated", help="Output directory for generated files.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    args = parser.parse_args()

    configure_logging(level=args.log_level)
    config = load_config(args.config)
    summary = generate_dataset(config, args.output)
    print(json.dumps(summary, indent=2))
    print(f"\nGenerated dataset at: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
