"""Data layer: synthetic generation, validation, and loading.

Public API:
    generate_dataset(config, output_dir) -> summary dict
    load_config(path) -> config dict
    validate_dataset(dataset_dir) -> ValidationResult

Ground-truth labels are written to separate label files and must never be
merged into model feature matrices (project brief §5).
"""

from graphshield.data.config import SCENARIOS, load_config, validate_config
from graphshield.data.generator import generate_dataset
from graphshield.data.validator import CheckResult, ValidationResult, validate_dataset

__all__ = [
    "SCENARIOS",
    "CheckResult",
    "ValidationResult",
    "generate_dataset",
    "load_config",
    "validate_config",
    "validate_dataset",
]
