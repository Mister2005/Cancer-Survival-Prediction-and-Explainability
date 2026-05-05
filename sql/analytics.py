"""
Phase 8: SQL Analytics Layer
Analytical queries for cohort analysis, mutation analysis, and model subgroup performance
"""

import os
import pandas as pd
import duckdb
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / 'data'
PROCESSED_DIR = DATA_DIR / 'processed'
OUTPUTS_DIR = Path(__file__).parent.parent / 'outputs'
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


class SQLAnalytics:
    """DuckDB-based SQL analytics"""

    def __init__(self):
        self.conn = duckdb.connect(':memory:')
        self.results = {}
        self.table_columns = set()

    def _require_columns(self, columns, query_name: str) -> bool:
        missing = [col for col in columns if col not in self.table_columns]
        if missing:
            logger.warning(f"{query_name} skipped (missing columns: {', '.join(missing)})")
            return False
        return True

    def load_data_to_duckdb(self):
        """Load processed data into DuckDB"""
        logger.info("Loading data into DuckDB...")

        combined_path = PROCESSED_DIR / 'combined_dataset.csv'

        if not combined_path.exists():
            logger.error(f"Data file not found: {combined_path}")
            return False

        # Register CSV as table
        combined_path_sql = combined_path.as_posix()
        self.conn.execute(f"""
            CREATE TABLE tcga_data AS
            SELECT * FROM read_csv_auto('{combined_path_sql}')
        """)

        columns_df = self.conn.execute("PRAGMA table_info('tcga_data')").fetchdf()
        self.table_columns = set(columns_df['name'].tolist())

        logger.info("Data loaded successfully")
        return True

    def query_cohort_summary(self) -> pd.DataFrame:
        """Q1: Cohort summary by cancer type"""
        logger.info("\nQ1: Cohort Summary by Cancer Type")

        if not self._require_columns(['cancer_type', 'E', 'T'], "Q1 Cohort Summary"):
            return pd.DataFrame()

        query = """
        SELECT
            cancer_type,
            COUNT(*) as total_samples,
            SUM(try_cast(E AS INTEGER)) as total_events,
            ROUND(100.0 * SUM(try_cast(E AS INTEGER)) / COUNT(*), 2) as event_rate_pct,
            ROUND(AVG(try_cast("clinical_age_at_diagnosis.diagnoses" AS DOUBLE)), 1) as avg_age,
            ROUND(AVG(try_cast(T AS DOUBLE)), 0) as avg_followup_days,
            MIN(try_cast(T AS DOUBLE)) as min_followup_days,
            MAX(try_cast(T AS DOUBLE)) as max_followup_days
        FROM tcga_data
        GROUP BY cancer_type
        ORDER BY cancer_type
        """

        result = self.conn.execute(query).fetchall()
        result_df = pd.DataFrame(result, columns=[
            'cancer_type', 'total_samples', 'total_events', 'event_rate_pct',
            'avg_age', 'avg_followup_days', 'min_followup_days', 'max_followup_days'
        ])

        logger.info(f"\n{result_df.to_string(index=False)}")
        result_df.to_csv(OUTPUTS_DIR / 'q1_cohort_summary.csv', index=False)

        return result_df

    def query_survival_by_stage(self) -> pd.DataFrame:
        """Q2: Survival rate by stage and cancer type"""
        logger.info("\nQ2: Survival Rate by Pathologic Stage")

        if not self._require_columns(['cancer_type', 'clinical_ajcc_pathologic_stage.diagnoses', 'E'], "Q2 Survival by Stage"):
            return pd.DataFrame()

        query = """
        SELECT
            cancer_type,
            COALESCE("clinical_ajcc_pathologic_stage.diagnoses", 'Unknown') as pathologic_stage,
            COUNT(*) as n_patients,
            SUM(try_cast(E AS INTEGER)) as n_events,
            ROUND(100.0 * SUM(try_cast(E AS INTEGER)) / COUNT(*), 2) as event_rate_pct
        FROM tcga_data
        WHERE "clinical_ajcc_pathologic_stage.diagnoses" IS NOT NULL
        GROUP BY cancer_type, "clinical_ajcc_pathologic_stage.diagnoses"
        ORDER BY cancer_type, pathologic_stage
        """

        try:
            result = self.conn.execute(query).fetchall()
            result_df = pd.DataFrame(result, columns=[
                'cancer_type', 'pathologic_stage', 'n_patients', 'n_events', 'event_rate_pct'
            ])

            logger.info(f"\n{result_df.to_string(index=False)}")
            result_df.to_csv(OUTPUTS_DIR / 'q2_survival_by_stage.csv', index=False)

            return result_df
        except Exception as e:
            logger.warning(f"Query failed: {e}")
            return pd.DataFrame()

    def query_five_year_survival_distribution(self) -> pd.DataFrame:
        """Q3: 5-year survival label distribution"""
        logger.info("\nQ3: 5-Year Survival Label Distribution")

        if not self._require_columns(['cancer_type', 'survival_5yr_label'], "Q3 5-Year Survival Distribution"):
            return pd.DataFrame()

        query = """
        SELECT
            cancer_type,
            survival_5yr_label,
            COUNT(*) as count,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY cancer_type), 2) as pct
        FROM tcga_data
        GROUP BY cancer_type, survival_5yr_label
        ORDER BY cancer_type, survival_5yr_label
        """

        try:
            result = self.conn.execute(query).fetchall()
            result_df = pd.DataFrame(result, columns=[
                'cancer_type', 'survival_5yr_label', 'count', 'pct'
            ])

            logger.info(f"\n{result_df.to_string(index=False)}")
            result_df.to_csv(OUTPUTS_DIR / 'q3_5yr_survival_distribution.csv', index=False)

            return result_df
        except Exception as e:
            logger.warning(f"Query failed: {e}")
            return pd.DataFrame()

    def query_demographic_distribution(self) -> pd.DataFrame:
        """Q4: Demographic distribution"""
        logger.info("\nQ4: Demographic Distribution")

        if not self._require_columns(['cancer_type', 'clinical_age_at_diagnosis.diagnoses'], "Q4 Demographics"):
            return pd.DataFrame()

        query = """
        SELECT
            cancer_type,
            COUNT(*) as total,
            ROUND(AVG(try_cast("clinical_age_at_diagnosis.diagnoses" AS DOUBLE)), 1) as mean_age,
            ROUND(STDDEV(try_cast("clinical_age_at_diagnosis.diagnoses" AS DOUBLE)), 1) as std_age
        FROM tcga_data
        WHERE "clinical_age_at_diagnosis.diagnoses" IS NOT NULL
        GROUP BY cancer_type
        ORDER BY cancer_type
        """

        try:
            result = self.conn.execute(query).fetchall()
            result_df = pd.DataFrame(result, columns=[
                'cancer_type', 'total', 'mean_age', 'std_age'
            ])

            logger.info(f"\n{result_df.to_string(index=False)}")
            result_df.to_csv(OUTPUTS_DIR / 'q4_demographic_distribution.csv', index=False)

            return result_df
        except Exception as e:
            logger.warning(f"Query failed: {e}")
            return pd.DataFrame()

    def query_event_distribution(self) -> pd.DataFrame:
        """Q5: Event (death) distribution"""
        logger.info("\nQ5: Event Distribution by Cancer Type")

        if not self._require_columns(['cancer_type', 'E', 'T'], "Q5 Event Distribution"):
            return pd.DataFrame()

        query = """
        SELECT
            cancer_type,
            E as vital_status,
            COUNT(*) as count,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY cancer_type), 2) as pct,
            ROUND(AVG(try_cast(T AS DOUBLE)), 0) as median_followup_days
        FROM tcga_data
        GROUP BY cancer_type, E
        ORDER BY cancer_type, E DESC
        """

        try:
            result = self.conn.execute(query).fetchall()
            result_df = pd.DataFrame(result, columns=[
                'cancer_type', 'vital_status', 'count', 'pct', 'median_followup_days'
            ])

            logger.info(f"\n{result_df.to_string(index=False)}")
            result_df.to_csv(OUTPUTS_DIR / 'q5_event_distribution.csv', index=False)

            return result_df
        except Exception as e:
            logger.warning(f"Query failed: {e}")
            return pd.DataFrame()

    def run_all_analytics(self):
        """Execute all SQL queries"""
        logger.info("\n" + "="*70)
        logger.info("PHASE 8: SQL ANALYTICS LAYER")
        logger.info("="*70)

        if not self.load_data_to_duckdb():
            return

        # Run all queries
        self.query_cohort_summary()
        self.query_survival_by_stage()
        self.query_five_year_survival_distribution()
        self.query_demographic_distribution()
        self.query_event_distribution()

        logger.info("\n" + "="*70)
        logger.info("PHASE 8 COMPLETE - Analytics saved to outputs/")
        logger.info("="*70)


def main():
    analytics = SQLAnalytics()
    analytics.run_all_analytics()


if __name__ == '__main__':
    main()
