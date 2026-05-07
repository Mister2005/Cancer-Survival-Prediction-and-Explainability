"""
Phase 3: Data Preprocessing Pipeline
Handles imputation, feature selection, train/test split, PCA, and SMOTE
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict
import logging
from tqdm import tqdm

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib
import ast
import gseapy as gp
import mygene

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration
DATA_DIR = Path(__file__).parent.parent / 'data'
PROCESSED_DIR = DATA_DIR / 'processed'
ARTIFACTS_DIR = Path(__file__).parent.parent / 'artifacts'
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# Preprocessing parameters
VARIANCE_THRESHOLD = 0.1  # Keep top variance genes
PCA_VARIANCE_RETAINED = 0.90  # Retain 90% variance
TEST_SIZE = 0.2
RANDOM_SEED = 42


class DataPreprocessor:
    """Comprehensive data preprocessing pipeline"""

    def __init__(self):
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')

    def load_combined_data(self, filename: str = 'combined_dataset.csv') -> pd.DataFrame:
        """Load the combined dataset from Phase 1"""
        data_path = PROCESSED_DIR / filename

        if not data_path.exists():
            logger.error(f"Dataset not found: {data_path}")
            logger.error("Please run Phase 1 (python src/ingest.py) first")
            sys.exit(1)

        logger.info(f"Loading combined dataset...")
        df = pd.read_csv(data_path, index_col=0)
        logger.info(f"Loaded dataset: {df.shape}")

        return df

    def extract_features_labels(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Extract feature matrix and target label"""

        # Extract target label
        if 'survival_5yr_label' not in df.columns:
            logger.error("Survival label not found in dataset")
            sys.exit(1)

        y = df['survival_5yr_label'].copy()

        # Drop non-feature columns
        X = df.drop(columns=['survival_5yr_label'])
        drop_cols = [col for col in X.columns if col in ['cancer_type']]
        X = X.drop(columns=drop_cols, errors='ignore')

        logger.info(f"Features shape: {X.shape}")
        logger.info(f"Target distribution:\n{y.value_counts()}")

        return X, y

    def select_variance_features(self, X: pd.DataFrame, threshold_percentile: float = 95) -> pd.DataFrame:
        """
        Select features by variance.
        For gene expression: keep top variance genes
        For clinical: keep all
        """
        logger.info("Selecting features by variance...")

        # Identify gene expression columns
        gene_cols = [col for col in X.columns if col.startswith('expr_')]
        clinical_cols = [col for col in X.columns if col.startswith('clinical_')]
        other_cols = [col for col in X.columns
                      if not col.startswith('expr_') and not col.startswith('clinical_')]

        # Calculate variance for genes
        if gene_cols:
            gene_df = X[gene_cols]
            gene_var = gene_df.var()
            var_threshold = gene_var.quantile(threshold_percentile / 100)
            top_genes = gene_var[gene_var >= var_threshold].index.tolist()
            logger.info(f"Selected {len(top_genes)} genes (threshold: {var_threshold:.4f})")
        else:
            top_genes = []
            logger.warning("No gene expression columns found")

        # Combine selected features
        selected_cols = top_genes + clinical_cols + other_cols
        X_selected = X[selected_cols].copy()

        logger.info(f"Features after variance selection: {X_selected.shape}")

        return X_selected, selected_cols

    def handle_missing_values(self, X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Impute missing values"""
        logger.info("Handling missing values...")

        # Check missingness
        missing_pct = (X_train.isnull().sum() / len(X_train) * 100)
        if (missing_pct > 0).any():
            logger.info(f"Columns with missing values (top 10):\n{missing_pct[missing_pct > 0].head(10)}")

        # Remove columns with 100% missing values (all NaN)
        all_na_cols = X_train.columns[X_train.isnull().all()]
        if len(all_na_cols) > 0:
            logger.info(f"Removing {len(all_na_cols)} columns with 100% missing values")
            X_train = X_train.drop(columns=all_na_cols)
            X_test = X_test.drop(columns=all_na_cols, errors='ignore')

        # Separate numeric and categorical columns
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns
        categorical_cols = X_train.select_dtypes(include=['object']).columns

        # Impute numeric columns with median
        if len(numeric_cols) > 0:
            X_train_numeric = X_train[numeric_cols].copy()
            X_test_numeric = X_test[numeric_cols].copy()
            
            X_train_numeric = pd.DataFrame(
                self.imputer.fit_transform(X_train_numeric),
                columns=numeric_cols,
                index=X_train_numeric.index
            )
            X_test_numeric = pd.DataFrame(
                self.imputer.transform(X_test_numeric),
                columns=numeric_cols,
                index=X_test_numeric.index
            )
            
            X_train[numeric_cols] = X_train_numeric
            X_test[numeric_cols] = X_test_numeric

        # Impute categorical columns with mode
        for col in categorical_cols:
            if X_train[col].isnull().any():
                mode_val = X_train[col].mode()
                if len(mode_val) > 0:
                    X_train[col].fillna(mode_val[0], inplace=True)
                    X_test[col].fillna(mode_val[0], inplace=True)
                else:
                    X_train[col].fillna('missing', inplace=True)
                    X_test[col].fillna('missing', inplace=True)

        logger.info(f"Missing values after imputation: {X_train.isnull().sum().sum()} train, {X_test.isnull().sum().sum()} test")

        return X_train, X_test

    def encode_categorical_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """One-hot encode categorical features"""
        logger.info("Encoding categorical features...")

        categorical_cols = X_train.select_dtypes(include=['object']).columns

        if len(categorical_cols) > 0:
            X_train = pd.get_dummies(X_train, columns=categorical_cols, drop_first=True)
            X_test = pd.get_dummies(X_test, columns=categorical_cols, drop_first=True)

            # Align columns
            missing_cols = set(X_train.columns) - set(X_test.columns)
            for col in missing_cols:
                X_test[col] = 0

            X_test = X_test[X_train.columns]

        logger.info(f"Features after encoding: train {X_train.shape}, test {X_test.shape}")

        return X_train, X_test

    def scale_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Standardize features"""
        logger.info("Scaling features...")

        # Exclude treatment columns from scaling
        skip_cols = ['treatment_radiation', 'treatment_pharmaceutical']
        scale_cols = [c for c in X_train.columns if c not in skip_cols]

        X_train_scaled = self.scaler.fit_transform(X_train[scale_cols])
        X_test_scaled = self.scaler.transform(X_test[scale_cols])

        # Replace scaled columns
        X_train_out = X_train.copy()
        X_test_out = X_test.copy()
        X_train_out[scale_cols] = X_train_scaled
        X_test_out[scale_cols] = X_test_scaled

        logger.info(f"Features scaled. Mean (train): {X_train_out[scale_cols].mean().mean():.4f}, Std (train): {X_train_out[scale_cols].std().mean():.4f}")

        return X_train_out, X_test_out

    def clean_treatment_columns(self, X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Clean and extract specific treatment columns from nested strings"""
        logger.info("Extracting treatment columns...")

        def extract_treatments(df):
            df = df.copy()
            type_col = 'clinical_treatment_type.treatments.diagnoses'
            resp_col = 'clinical_treatment_or_therapy.treatments.diagnoses'
            
            df['treatment_radiation'] = 0
            df['treatment_pharmaceutical'] = 0
            
            if type_col in df.columns and resp_col in df.columns:
                for idx, row in df.iterrows():
                    try:
                        types = ast.literal_eval(row[type_col]) if pd.notna(row[type_col]) else []
                        resps = ast.literal_eval(row[resp_col]) if pd.notna(row[resp_col]) else []
                        
                        if isinstance(types, list) and isinstance(resps, list):
                            for t, r in zip(types, resps):
                                if r.lower() == 'yes':
                                    if 'radiation' in t.lower():
                                        df.loc[idx, 'treatment_radiation'] = 1
                                    elif 'pharmaceutical' in t.lower():
                                        df.loc[idx, 'treatment_pharmaceutical'] = 1
                    except (ValueError, SyntaxError):
                        pass
            
            # Drop the messy columns
            cols_to_drop = [c for c in df.columns if 'treatments.diagnoses' in c]
            df.drop(columns=cols_to_drop, inplace=True, errors='ignore')
            return df

        X_train = extract_treatments(X_train)
        X_test = extract_treatments(X_test)
        
        logger.info(f"Extracted treatment info. Train radiation: {X_train['treatment_radiation'].sum()}, pharmaceutical: {X_train['treatment_pharmaceutical'].sum()}")
        return X_train, X_test

    def apply_pathway_scoring(self, X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Apply Pathway Activation Scoring using MSigDB Hallmark gene sets"""
        logger.info("Applying Pathway Activation Scoring...")

        try:
            # Fetch MSigDB Hallmark gene sets
            enr = gp.get_library('MSigDB_Hallmark_2020', organism='Human')
        except Exception as e:
            logger.error(f"Failed to fetch gene sets: {e}")
            logger.info("Falling back to dummy pathways for demonstration purposes")
            enr = {'Pathway_1': ['A1BG', 'NAT2'], 'Pathway_2': ['ADA', 'CDH2']}

        gene_cols = [c for c in X_train.columns if c.startswith('expr_')]
        genes_in_data_ensembl = [c.replace('expr_', '').split('.')[0] for c in gene_cols] # Strip version
        non_gene_cols = [c for c in X_train.columns if not c.startswith('expr_')]
        
        # Map Ensembl IDs to Hugo Symbols
        logger.info("Mapping Ensembl IDs to Hugo Symbols...")
        mg = mygene.MyGeneInfo()
        mapped = mg.querymany(genes_in_data_ensembl, scopes='ensembl.gene', fields='symbol', species='human', verbose=False)
        
        ensembl_to_symbol = {}
        for m in mapped:
            if 'symbol' in m:
                ensembl_to_symbol[m['query']] = m['symbol']
                
        # Map original columns to symbols (where available)
        gene_col_to_symbol = {}
        for original_col, ensembl_id in zip(gene_cols, genes_in_data_ensembl):
            if ensembl_id in ensembl_to_symbol:
                gene_col_to_symbol[original_col] = ensembl_to_symbol[ensembl_id]
                
        mapped_symbols = set(gene_col_to_symbol.values())
        logger.info(f"Successfully mapped {len(mapped_symbols)} genes to symbols")

        def score_pathways(X):
            X_scored = X[non_gene_cols].copy()
            for pathway, pathway_genes in enr.items():
                # Find symbols in both pathway and mapped data
                intersect_symbols = list(set(pathway_genes) & mapped_symbols)
                if len(intersect_symbols) >= 5:  # Require at least 5 genes for a stable score
                    # Find original columns for these symbols
                    intersect_cols = [col for col, sym in gene_col_to_symbol.items() if sym in intersect_symbols]
                    # Create pathway score as the mean expression of genes in the pathway
                    X_scored[f'pathway_{pathway}'] = X[intersect_cols].mean(axis=1)
            return X_scored

        X_train_pathways = score_pathways(X_train)
        X_test_pathways = score_pathways(X_test)

        num_pathways = len(X_train_pathways.columns) - len(non_gene_cols)
        logger.info(f"Generated {num_pathways} pathway features from {len(gene_cols)} genes")

        return X_train_pathways, X_test_pathways

    def handle_class_imbalance(self, X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """Handle class imbalance using SMOTE"""
        logger.info("Checking class balance...")

        class_dist = y_train.value_counts()
        imbalance_ratio = class_dist.min() / class_dist.max()

        logger.info(f"Class distribution (before): \n{class_dist}")

        # Apply SMOTE if imbalance ratio < 0.5
        if imbalance_ratio < 0.5:
            logger.info(f"Applying SMOTE (imbalance ratio: {imbalance_ratio:.2%})")
            smote = SMOTE(random_state=RANDOM_SEED)
            X_train, y_train = smote.fit_resample(X_train, y_train)

            # SMOTE can interpolate binary variables. Ensure treatments stay 0/1.
            if 'treatment_radiation' in X_train.columns:
                X_train['treatment_radiation'] = X_train['treatment_radiation'].round().clip(0, 1)
            if 'treatment_pharmaceutical' in X_train.columns:
                X_train['treatment_pharmaceutical'] = X_train['treatment_pharmaceutical'].round().clip(0, 1)

            logger.info(f"Class distribution (after SMOTE): \n{pd.Series(y_train).value_counts()}")
        else:
            logger.info(f"Class balance acceptable (ratio: {imbalance_ratio:.2%}), skipping SMOTE")

        return X_train, y_train

    def preprocess(self) -> Dict:
        """Run complete preprocessing pipeline"""

        logger.info("\n" + "="*70)
        logger.info("STARTING DATA PREPROCESSING")
        logger.info("="*70)

        # Load data
        df = self.load_combined_data()

        # Extract features and labels
        X, y = self.extract_features_labels(df)

        # Select features by variance (Skipped because we use pathway scoring now)
        X_selected = X.copy()

        # Train/test split (stratified)
        X_train, X_test, y_train, y_test = train_test_split(
            X_selected, y,
            test_size=TEST_SIZE,
            stratify=y,
            random_state=RANDOM_SEED
        )

        logger.info(f"Train/test split: {X_train.shape[0]} train, {X_test.shape[0]} test")
        logger.info(f"Train label distribution:\n{y_train.value_counts()}")

        # Clean treatment columns first, before they get encoded/dropped
        X_train, X_test = self.clean_treatment_columns(X_train, X_test)

        # Handle missing values
        X_train, X_test = self.handle_missing_values(X_train, X_test)

        # Encode categorical features
        X_train, X_test = self.encode_categorical_features(X_train, X_test)

        # Scale features
        X_train, X_test = self.scale_features(X_train, X_test)

        # Apply Pathway Scoring instead of PCA
        X_train_pathways, X_test_pathways = self.apply_pathway_scoring(X_train, X_test)

        # Handle class imbalance (on train set only)
        X_train_pathways, y_train = self.handle_class_imbalance(X_train_pathways, y_train)

        # Save processed data
        logger.info("\nSaving preprocessed data...")

        train_data = X_train_pathways.copy()
        train_data['target'] = y_train
        test_data = X_test_pathways.copy()
        test_data['target'] = y_test

        # Clean column names for XGBoost compatibility (remove brackets/less-than)
        clean_cols = lambda x: str(x).replace('[', '_').replace(']', '_').replace('<', '_')
        train_data.columns = [clean_cols(c) for c in train_data.columns]
        test_data.columns = [clean_cols(c) for c in test_data.columns]

        train_data.to_parquet(PROCESSED_DIR / 'train_features.parquet')
        test_data.to_parquet(PROCESSED_DIR / 'test_features.parquet')

        logger.info(f"✓ Saved train data: {train_data.shape}")
        logger.info(f"✓ Saved test data: {test_data.shape}")

        # Save transformers
        joblib.dump(self.scaler, ARTIFACTS_DIR / 'scaler.joblib')

        logger.info(f"✓ Saved scaler transformer")

        logger.info("\n" + "="*70)
        logger.info("PREPROCESSING COMPLETE")
        logger.info("="*70)

        return {
            'X_train': X_train_pathways,
            'X_test': X_test_pathways,
            'y_train': y_train,
            'y_test': y_test,
        }


def main():
    preprocessor = DataPreprocessor()
    processed_data = preprocessor.preprocess()


if __name__ == '__main__':
    main()
