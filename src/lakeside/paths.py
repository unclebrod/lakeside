"""Define project, competition data, and model output directories."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]  # Directory top level

DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "output"
