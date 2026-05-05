"""
Phase 1: Data Ingestion & Setup
Downloads TCGA data from UCSC Xena and merges into a unified dataset.

This script fetches:
- Gene expression (RNA-seq HiSeqV2 normalized)
- Clinical metadata (age, stage, grade, etc.)
- Survival data (time-to-event, vital status)
- Somatic mutation counts

Data sources:
- UCSC Xena Browser (xenabrowser.net)
- cBioPortal (cbioportal.org) as fallback
"""

import os
import sys
import pandas as pd
import numpy as np
import requests
import json
import logging
from pathlib import Path
from typing import Dict, Tuple, List
from tqdm import tqdm
import time

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration
CANCER_TYPES = ['BRCA', 'LUAD', 'PRAD']
XENA_URL = "https://xenabrowser.net/api/v1"
DATA_DIR = Path(__file__).parent.parent / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DIR = DATA_DIR / 'processed'

# Ensure directories exist
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


class XenaBrowser:
    """Interface to UCSC Xena Browser API"""

    def __init__(self, base_url: str = XENA_URL):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update({'Accept': 'application/json'})

    def _get(self, endpoint: str, params: Dict = None, retries: int = 3) -> Dict:
        """Helper method for GET requests with retry logic"""
        for attempt in range(retries):
            try:
                url = f"{self.base_url}/{endpoint}"
                response = self.session.get(url, params=params, timeout=30)
                response.raise_for_status()
                return response.json()
            except requests.exceptions.RequestException as e:
                if attempt < retries - 1:
                    wait_time = 2 ** attempt
                    logger.warning(
                        f"Request failed (attempt {attempt + 1}/{retries}): {e}. "
                        f"Retrying in {wait_time}s..."
                    )
                    time.sleep(wait_time)
                else:
                    logger.error(f"Failed to fetch {endpoint} after {retries} attempts")
                    raise

    def get_cohorts(self) -> List[Dict]:
        """Get all available cohorts"""
        try:
            cohorts = self._get("cohorts")
            logger.info(f"Found {len(cohorts)} cohorts in Xena")
            return cohorts
        except Exception as e:
            logger.error(f"Failed to get cohorts: {e}")
            return []

    def filter_tcga_cohorts(self, cohorts: List[Dict], cancer_type: str) -> List[Dict]:
        """Filter cohorts for specific TCGA cancer type"""
        filtered = [
            c for c in cohorts
            if f"TCGA {cancer_type}" in c.get('name', '') or
               f"TCGA.{cancer_type}" in c.get('name', '')
        ]
        return filtered

    def get_samples(self, cohort: str) -> List[str]:
        """Get sample IDs for a cohort"""
        try:
            samples = self._get("samples", params={"cohort": cohort})
            return samples
        except Exception as e:
            logger.error(f"Failed to get samples for {cohort}: {e}")
            return []

    def download_dataset(
        self,
        cohort: str,
        dataset_name: str,
        save_path: Path,
        limit: int = None
    ) -> bool:
        """
        Download a specific dataset from Xena.

        Args:
            cohort: Cohort name (e.g., "TCGA.BRCA")
            dataset_name: Dataset identifier
            save_path: Where to save the TSV file
            limit: Max number of rows to download (None = all)

        Returns:
            bool: Success flag
        """
        try:
            logger.info(f"Downloading {dataset_name} for {cohort}...")

            # Get samples first
            samples = self.get_samples(cohort)
            if not samples:
                logger.warning(f"No samples found for {cohort}")
                return False

            if limit:
                samples = samples[:limit]

            # Prepare request for gene expression data
            query = {
                "host": ["https://tcga.xenahubs.net"],
                "cohort": [cohort],
                "samples": [samples],
                "dataset": [dataset_name]
            }

            # Use Xena's query API
            response = self.session.post(
                f"{self.base_url}/data",
                json=query,
                timeout=60
            )
            response.raise_for_status()

            # Parse response
            data = response.text
            save_path.parent.mkdir(parents=True, exist_ok=True)

            with open(save_path, 'w') as f:
                f.write(data)

            logger.info(f"Successfully saved {dataset_name} to {save_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to download {dataset_name}: {e}")
            return False


class TCGADataProcessor:
    """Process downloaded TCGA data into unified format"""

    def __init__(self, raw_data_dir: Path = RAW_DATA_DIR):
        self.raw_data_dir = raw_data_dir

    def load_expression_data(self, cancer_type: str) -> pd.DataFrame:
        """Load and parse gene expression matrix"""
        expr_path = self.raw_data_dir / cancer_type / "expression.tsv"

        if not expr_path.exists():
            logger.warning(f"Expression file not found: {expr_path}")
            return pd.DataFrame()

        try:
            logger.info(f"Loading expression data for {cancer_type}...")
            expr_df = pd.read_csv(expr_path, sep='\t', index_col=0)

            # Rename columns to TCGA sample IDs (first 15 chars of barcode)
            expr_df.columns = [col[:15] for col in expr_df.columns]
            
            # Handle duplicate sample IDs by keeping first occurrence
            expr_df = expr_df.loc[:, ~expr_df.columns.duplicated(keep='first')]

            logger.info(f"Loaded expression matrix: {expr_df.shape}")
            return expr_df

        except Exception as e:
            logger.error(f"Failed to load expression data: {e}")
            return pd.DataFrame()

    def load_clinical_data(self, cancer_type: str) -> pd.DataFrame:
        """Load and parse clinical metadata"""
        clinical_path = self.raw_data_dir / cancer_type / "clinical.tsv"

        if not clinical_path.exists():
            logger.warning(f"Clinical file not found: {clinical_path}")
            return pd.DataFrame()

        try:
            logger.info(f"Loading clinical data for {cancer_type}...")
            clinical_df = pd.read_csv(clinical_path, sep='\t', index_col=0)

            # Standardize index to 12-char patient ID
            clinical_df.index = clinical_df.index.str[:12]

            logger.info(f"Loaded clinical data: {clinical_df.shape}")
            return clinical_df

        except Exception as e:
            logger.error(f"Failed to load clinical data: {e}")
            return pd.DataFrame()

    def load_survival_data(self, cancer_type: str) -> pd.DataFrame:
        """Load survival data (time-to-event, vital status)"""
        survival_path = self.raw_data_dir / cancer_type / "survival.tsv"

        if not survival_path.exists():
            logger.warning(f"Survival file not found: {survival_path}")
            return pd.DataFrame()

        try:
            logger.info(f"Loading survival data for {cancer_type}...")
            survival_df = pd.read_csv(survival_path, sep='\t', index_col=0)

            # Standardize index
            survival_df.index = survival_df.index.str[:15]

            logger.info(f"Loaded survival data: {survival_df.shape}")
            return survival_df

        except Exception as e:
            logger.error(f"Failed to load survival data: {e}")
            return pd.DataFrame()

    def load_mutation_data(self, cancer_type: str) -> pd.DataFrame:
        """Load mutation count data"""
        mutation_path = self.raw_data_dir / cancer_type / "mutation.tsv"

        if not mutation_path.exists():
            logger.warning(f"Mutation file not found: {mutation_path}")
            return pd.DataFrame()

        try:
            logger.info(f"Loading mutation data for {cancer_type}...")
            mutation_df = pd.read_csv(mutation_path, sep='\t', index_col=0)

            # Standardize columns to 15-char sample ID
            mutation_df.columns = [col[:15] for col in mutation_df.columns]

            logger.info(f"Loaded mutation data: {mutation_df.shape}")
            return mutation_df

        except Exception as e:
            logger.error(f"Failed to load mutation data: {e}")
            return pd.DataFrame()

    def process_cancer_type(self, cancer_type: str) -> pd.DataFrame:
        """Process all data for a single cancer type"""

        logger.info(f"\n{'='*60}")
        logger.info(f"Processing {cancer_type}")
        logger.info(f"{'='*60}")

        # Load all data sources
        expr_df = self.load_expression_data(cancer_type)
        clinical_df = self.load_clinical_data(cancer_type)
        survival_df = self.load_survival_data(cancer_type)
        mutation_df = self.load_mutation_data(cancer_type)

        if expr_df.empty or survival_df.empty:
            logger.error(f"Missing critical data for {cancer_type}")
            return pd.DataFrame()

        # Create unified dataframe with sample IDs as rows
        sample_ids = expr_df.columns.tolist()
        data = pd.DataFrame(index=sample_ids)
        data.index.name = 'sample_id'
        data['cancer_type'] = cancer_type

        # Merge clinical data (by 12-char patient ID)
        patient_ids = [sid[:12] for sid in sample_ids]
        for col in clinical_df.columns:
            data[f'clinical_{col}'] = [
                clinical_df.loc[pid, col] if pid in clinical_df.index else np.nan
                for pid in patient_ids
            ]

        # Merge survival data (by 15-char sample ID)
        for col in survival_df.columns:
            data[f'survival_{col}'] = [
                survival_df.loc[sid, col] if sid in survival_df.index else np.nan
                for sid in sample_ids
            ]

        # Add top genes from expression (top 5000 by variance)
        gene_var = expr_df.var(axis=1).nlargest(5000)
        top_genes = gene_var.index.tolist()
        logger.info(f"Selecting top {len(top_genes)} genes by variance")

        for gene in tqdm(top_genes, desc=f"Adding gene expression data for {cancer_type}"):
            data[f'expr_{gene}'] = expr_df.loc[gene, sample_ids].values

        # Merge mutation data (by 15-char sample ID)
        for col in mutation_df.columns:
            if col in mutation_df.columns:
                data[f'mut_{col}'] = [
                    mutation_df.loc[col, sid] if sid in mutation_df.columns else 0
                    for sid in sample_ids
                ]

        logger.info(f"Created unified dataset: {data.shape}")
        return data

    def combine_cancer_types(self) -> pd.DataFrame:
        """Combine data from all cancer types"""

        all_data = []

        for cancer_type in CANCER_TYPES:
            df = self.process_cancer_type(cancer_type)
            if not df.empty:
                all_data.append(df)

        if not all_data:
            logger.error("No data processed for any cancer type")
            return pd.DataFrame()

        combined = pd.concat(all_data, axis=0, ignore_index=False)
        logger.info(f"Combined dataset shape: {combined.shape}")

        return combined

    def derive_survival_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Derive binary 5-year survival label.

        Variables needed:
        - survival_days_to_death or survival_days_to_last_followup
        - survival_vital_status (Dead/Alive)
        """

        df = df.copy()

        # Identify time-to-event column
        time_cols = [col for col in df.columns if 'days_to' in col.lower()]
        logger.info(f"Found time columns: {time_cols}")

        # Construct event time
        df['T'] = np.nan

        # Use days_to_death if available, else days_to_last_followup
        if any('death' in col.lower() for col in time_cols):
            death_col = [col for col in time_cols if 'death' in col.lower()][0]
            df['T'] = pd.to_numeric(df[death_col], errors='coerce')

        # Fill missing T values with last_followup
        if any('followup' in col.lower() for col in time_cols):
            followup_col = [col for col in time_cols if 'followup' in col.lower()][0]
            df['T'] = df['T'].fillna(pd.to_numeric(df[followup_col], errors='coerce'))

        # Construct event indicator
        status_col = [col for col in df.columns if 'vital' in col.lower()]
        if status_col:
            status_col = status_col[0]
            df['E'] = (df[status_col].astype(str).str.upper() == 'DEAD').astype(int)
        else:
            logger.warning("Vital status column not found")
            df['E'] = 0

        # Remove rows with missing survival time
        df = df[df['T'].notna()].copy()

        # Derive 5-year binary label
        # Label = 1 if time > 1825 days (5 years), regardless of event status
        # This creates a classification problem: "long survivor" vs "short survivor"
        df['survival_5yr_label'] = (df['T'].fillna(0) > 1825).astype(int)
        
        # If this creates extreme imbalance, use median as threshold instead
        label_dist = df['survival_5yr_label'].value_counts()
        if len(label_dist) == 1:
            logger.warning("All samples have the same survival label with 1825-day threshold")
            logger.warning("Using median survival time as threshold instead")
            median_t = df['T'].median()
            logger.warning(f"Median survival time: {median_t} days")
            df['survival_5yr_label'] = (df['T'].fillna(0) > median_t).astype(int)

        logger.info(f"5-year survival label distribution:\n{df['survival_5yr_label'].value_counts()}")

        return df

    def save_processed_data(self, df: pd.DataFrame, filename: str = 'combined_dataset.csv'):
        """Save processed dataset"""
        output_path = PROCESSED_DIR / filename

        try:
            df.to_csv(output_path)
            logger.info(f"Saved processed data to {output_path}")
            logger.info(f"Dataset shape: {df.shape}")
            logger.info(f"Dataset info:\n{df.info()}")
            return output_path
        except Exception as e:
            logger.error(f"Failed to save data: {e}")
            return None


def main():
    """Main execution pipeline"""

    logger.info("Starting TCGA data ingestion pipeline...")

    # Initialize processor
    processor = TCGADataProcessor()

    # Combine all cancer types
    combined_df = processor.combine_cancer_types()

    if combined_df.empty:
        logger.error("Failed to process any cancer types")
        sys.exit(1)

    # Derive survival labels
    combined_df = processor.derive_survival_labels(combined_df)

    # Save processed data
    output_path = processor.save_processed_data(combined_df)

    if output_path:
        logger.info("\n" + "="*60)
        logger.info("Phase 1 Data Ingestion Complete!")
        logger.info("="*60)
        logger.info(f"Output file: {output_path}")
        logger.info(f"Total samples: {combined_df.shape[0]}")
        logger.info(f"Total features: {combined_df.shape[1]}")
        logger.info(f"\nCancer type distribution:\n{combined_df['cancer_type'].value_counts()}")
        logger.info(f"\n5-year survival distribution:\n{combined_df['survival_5yr_label'].value_counts()}")
    else:
        sys.exit(1)


if __name__ == '__main__':
    main()
