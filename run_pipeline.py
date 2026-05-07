"""
Main Orchestration Script - Runs entire pipeline
Run with: python run_pipeline.py
"""

import os
import sys
import subprocess
import logging
import argparse
import shutil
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


def find_rscript(rscript_path: str | None) -> str | None:
    if rscript_path:
        if Path(rscript_path).exists():
            return rscript_path
        resolved = shutil.which(rscript_path)
        return resolved
    return shutil.which("Rscript")


def run_r_phase(phase_num: int, rscript_path: str, args: list[str], description: str) -> bool:
    logger.info("\n" + "="*80)
    logger.info(f"PHASE {phase_num}: {description}")
    logger.info("="*80)

    try:
        subprocess.run(
            [rscript_path] + args,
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


def main(argv: list[str] | None = None):
    """Execute full pipeline"""

    parser = argparse.ArgumentParser(description="Run the Cancer Survival Prediction pipeline")
    parser.add_argument("--run-eda", action="store_true", help="Run Phase 2 (R EDA report)")
    parser.add_argument("--run-dashboard", action="store_true", help="Run Phase 7 (Shiny dashboard). Blocks until app is stopped.")
    parser.add_argument("--run-r", action="store_true", help="Run Phase 2 and Phase 7")
    parser.add_argument("--rscript", default=None, help="Path to Rscript.exe if not on PATH")
    args = parser.parse_args(argv)

    if args.run_r:
        args.run_eda = True
        args.run_dashboard = True

    logger.info("\n" + "="*80)
    logger.info("CANCER SURVIVAL PREDICTION - FULL PIPELINE")
    logger.info("="*80)

    phases = [
        (1, 'src/verify_data.py', 'Data Verification'),
        (3, 'src/preprocess.py', 'Data Preprocessing'),
        (4, 'src/models/cox_model.py', 'Cox Proportional Hazards Model'),
        (5, 'src/models/xgboost_model.py', 'XGBoost Classification Model'),
        (6, 'src/models/causal_model.py', 'Causal ML Modeling'),
        (8, 'src/explainability/shap_analysis.py', 'SHAP Explainability'),
        (9, 'src/explainability/counterfactuals.py', 'Counterfactual Explanations'),
        (10, 'sql/analytics.py', 'SQL Analytics'),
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

    if not failed and (args.run_eda or args.run_dashboard):
        rscript_path = find_rscript(args.rscript)
        if not rscript_path:
            logger.error("Rscript not found. Install R or provide --rscript path.")
            if args.run_eda:
                failed.append(2)
            if args.run_dashboard:
                failed.append(7)
        else:
            if args.run_eda:
                ok = run_r_phase(2, rscript_path, ["-e", "rmarkdown::render('R/eda_report.Rmd')"], "EDA Report")
                (completed if ok else failed).append(2)
            if args.run_dashboard:
                ok = run_r_phase(7, rscript_path, ["-e", "shiny::runApp('R/shiny_app/', launch.browser = TRUE)"], "Shiny Dashboard")
                (completed if ok else failed).append(7)

    # Summary
    logger.info("\n" + "="*80)
    logger.info("PIPELINE EXECUTION SUMMARY")
    logger.info("="*80)

    if completed:
        logger.info(f"✓ Completed phases: {', '.join(map(str, completed))}")

    if failed:
        logger.error(f"✗ Failed phases: {', '.join(map(str, failed))}")
        logger.error("\nNote: Phases 2 (EDA in R) and 7 (Shiny Dashboard) require Rscript.")
        logger.error("Run them manually with:")
        logger.info("  Phase 2: Rscript -e \"rmarkdown::render('R/eda_report.Rmd')\"")
        logger.info("  Phase 7: Rscript -e 'shiny::runApp(\"R/shiny_app/\")'")
    else:
        logger.info("\n✓ All phases completed successfully!")
        logger.info("\nNext steps:")
        if not args.run_eda:
            logger.info("  1. Run Phase 2 (EDA): Rscript -e \"rmarkdown::render('R/eda_report.Rmd')\"")
        if not args.run_dashboard:
            logger.info("  2. Run Phase 7 (Dashboard): Rscript -e 'shiny::runApp(\"R/shiny_app/\")'")
        if not (args.run_eda or args.run_dashboard):
            logger.info("  To include R phases in the pipeline: python run_pipeline.py --run-eda --run-dashboard")

    logger.info("\n" + "="*80)


if __name__ == '__main__':
    main()
