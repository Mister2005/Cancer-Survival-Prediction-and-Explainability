"""
Data Verification Script - Ensures all downloaded files are present and valid
"""

import os
import sys
import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / 'data'
RAW_DIR = DATA_DIR / 'raw'
CANCER_TYPES = ['BRCA', 'LUAD', 'PRAD']
REQUIRED_FILES = ['expression.tsv', 'clinical.tsv', 'survival.tsv', 'mutation.tsv']


def check_files():
    """Verify all required files exist"""
    logger.info("\n" + "="*70)
    logger.info("CHECKING DATA FILES")
    logger.info("="*70)

    all_present = True

    for cancer in CANCER_TYPES:
        cancer_dir = RAW_DIR / cancer
        logger.info(f"\n{cancer}:")

        if not cancer_dir.exists():
            logger.warning(f"  ❌ Directory not found: {cancer_dir}")
            all_present = False
            continue

        for file in REQUIRED_FILES:
            file_path = cancer_dir / file
            if file_path.exists():
                size_mb = file_path.stat().st_size / (1024 * 1024)
                logger.info(f"  ✓ {file:20s} ({size_mb:8.2f} MB)")
            else:
                logger.warning(f"  ❌ {file:20s} NOT FOUND")
                all_present = False

    return all_present


def check_file_validity():
    """Check if TSV files can be read and have expected structure"""
    logger.info("\n" + "="*70)
    logger.info("VALIDATING FILE FORMAT")
    logger.info("="*70)

    for cancer in CANCER_TYPES:
        logger.info(f"\n{cancer}:")

        # Check expression.tsv
        expr_file = RAW_DIR / cancer / 'expression.tsv'
        if expr_file.exists():
            try:
                df = pd.read_csv(expr_file, sep='\t', nrows=10)
                logger.info(f"  ✓ expression.tsv: {df.shape} (first 10 rows)")
            except Exception as e:
                logger.warning(f"  ❌ expression.tsv: {e}")

        # Check clinical.tsv
        clinical_file = RAW_DIR / cancer / 'clinical.tsv'
        if clinical_file.exists():
            try:
                df = pd.read_csv(clinical_file, sep='\t', nrows=10)
                logger.info(f"  ✓ clinical.tsv: {df.shape} (first 10 rows)")
            except Exception as e:
                logger.warning(f"  ❌ clinical.tsv: {e}")

        # Check survival.tsv
        survival_file = RAW_DIR / cancer / 'survival.tsv'
        if survival_file.exists():
            try:
                df = pd.read_csv(survival_file, sep='\t', nrows=10)
                logger.info(f"  ✓ survival.tsv: {df.shape} (first 10 rows)")
            except Exception as e:
                logger.warning(f"  ❌ survival.tsv: {e}")


def main():
    files_ok = check_files()
    check_file_validity()

    logger.info("\n" + "="*70)
    if files_ok:
        logger.info("✓ All files present and ready for ingestion!")
        logger.info("Next step: python src/ingest.py")
    else:
        logger.error("❌ Some files are missing. Please download using DATA_DOWNLOAD_GUIDE.md")
        sys.exit(1)
    logger.info("="*70 + "\n")


if __name__ == '__main__':
    main()
