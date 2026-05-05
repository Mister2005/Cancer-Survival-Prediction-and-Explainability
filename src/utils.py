"""
Shared utilities for the Cancer Survival Prediction pipeline
"""

import os
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np


# --- Project Paths ---
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Ensure output directories exist
for d in [ARTIFACTS_DIR, OUTPUTS_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# --- Logging ---
def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create a configured logger instance"""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# --- Data Loading ---
def load_combined_dataset(
    filename: str = "combined_dataset.csv",
) -> pd.DataFrame:
    """Load the combined TCGA dataset from processed directory"""
    path = PROCESSED_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Run Phase 1 (python src/ingest.py) first."
        )
    return pd.read_csv(path, index_col=0)


def load_train_test() -> tuple:
    """Load preprocessed train/test parquet files"""
    train_path = PROCESSED_DIR / "train_features.parquet"
    test_path = PROCESSED_DIR / "test_features.parquet"

    for p in [train_path, test_path]:
        if not p.exists():
            raise FileNotFoundError(
                f"Preprocessed data not found at {p}. "
                "Run Phase 3 (python src/preprocess.py) first."
            )

    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)

    X_train = train.drop(columns=["target"])
    y_train = train["target"]
    X_test = test.drop(columns=["target"])
    y_test = test["target"]

    return X_train, X_test, y_train, y_test


# --- Feature Helpers ---
def get_gene_columns(df: pd.DataFrame) -> list:
    """Return list of gene expression columns"""
    return [c for c in df.columns if c.startswith("expr_")]


def get_clinical_columns(df: pd.DataFrame) -> list:
    """Return list of clinical feature columns"""
    return [c for c in df.columns if c.startswith("clinical_")]


def get_mutation_columns(df: pd.DataFrame) -> list:
    """Return list of mutation columns"""
    return [c for c in df.columns if c.startswith("mut_")]


# --- Constants ---
CANCER_TYPES = ["BRCA", "LUAD", "PRAD"]
RANDOM_SEED = 42
TARGET_COL = "survival_5yr_label"
TIME_COL = "T"
EVENT_COL = "E"
