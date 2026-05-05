"""
Main Orchestration Script - Runs entire pipeline
Run with: python run_pipeline.py
"""

import os
import sys
import subprocess
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent


def run_phase(phase_num: int, script_path: str, description: str) -> bool:
    """Execute a pipeline phase"""
    logger.info("\n" + "="*80)
    logger.info(f"PHASE {phase_num}: {description}")
    logger.info("="*80)

    script = PROJECT_ROOT / script_path

    if not script.exists():
        logger.error(f"Script not found: {script}")
        return False

    try:
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(PROJECT_ROOT),
            capture_output=False,
            check=True
        )
        logger.info(f"✓ Phase {phase_num} completed successfully")
        return True

    except subprocess.CalledProcessError as e:
        logger.error(f"✗ Phase {phase_num} failed with error code {e.returncode}")
        return False
    except Exception as e:
        logger.error(f"✗ Phase {phase_num} failed: {e}")
        return False


def main():
    """Execute full pipeline"""

    logger.info("\n" + "="*80)
    logger.info("CANCER SURVIVAL PREDICTION - FULL PIPELINE")
    logger.info("="*80)

    phases = [
        (1, 'src/verify_data.py', 'Data Verification'),
        (3, 'src/preprocess.py', 'Data Preprocessing'),
        (4, 'src/models/cox_model.py', 'Cox Proportional Hazards Model'),
        (5, 'src/models/xgboost_model.py', 'XGBoost Classification Model'),
        (6, 'src/explainability/shap_analysis.py', 'SHAP Explainability'),
        (8, 'sql/analytics.py', 'SQL Analytics'),
    ]

    completed = []
    failed = []

    for phase_num, script_path, description in phases:
        if run_phase(phase_num, script_path, description):
            completed.append(phase_num)
        else:
            failed.append(phase_num)
            logger.error(f"\nStopping pipeline due to Phase {phase_num} failure")
            break

    # Summary
    logger.info("\n" + "="*80)
    logger.info("PIPELINE EXECUTION SUMMARY")
    logger.info("="*80)

    if completed:
        logger.info(f"✓ Completed phases: {', '.join(map(str, completed))}")

    if failed:
        logger.error(f"✗ Failed phases: {', '.join(map(str, failed))}")
        logger.error("\nNote: Phases 2 (EDA in R) and 7 (Shiny Dashboard) are separate")
        logger.error("Run them manually with:")
        logger.info("  Phase 2: Rscript R/eda_report.R")
        logger.info("  Phase 7: Rscript -e 'shiny::runApp(\"R/shiny_app/\")'")
    else:
        logger.info("\n✓ All phases completed successfully!")
        logger.info("\nNext steps:")
        logger.info("  1. Run Phase 2 (EDA): Rscript R/eda_report.R")
        logger.info("  2. Run Phase 7 (Dashboard): Rscript -e 'shiny::runApp(\"R/shiny_app/\")'")

    logger.info("\n" + "="*80)


if __name__ == '__main__':
    main()
