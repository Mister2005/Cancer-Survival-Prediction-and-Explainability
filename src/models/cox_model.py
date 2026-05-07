"""
Phase 4: Cox Proportional Hazards Model
Survival analysis with hazard ratio estimation and concordance index calculation
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
import joblib

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
PROCESSED_DIR = DATA_DIR / 'processed'
ARTIFACTS_DIR = PROJECT_ROOT / 'artifacts'
OUTPUTS_DIR = PROJECT_ROOT / 'outputs'
FIGURES_DIR = OUTPUTS_DIR / 'figures'

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


class CoxSurvivalAnalysis:
    """Cox Proportional Hazards model for survival analysis"""

    def __init__(self):
        self.cox_models = {}  # Per-cancer models
        self.cox_global = None  # Global model
        self.metrics = {}

    def load_data_with_survival_info(self) -> pd.DataFrame:
        """Load combined dataset with survival information for Cox analysis"""
        combined_path = PROCESSED_DIR / 'combined_dataset.csv'

        if not combined_path.exists():
            logger.error("Combined dataset not found. Run Phase 1 first.")
            sys.exit(1)

        logger.info("Loading combined dataset...")
        df = pd.read_csv(combined_path, index_col=0)

        # Construct T (time-to-event) and E (event indicator)
        df['T'] = np.nan
        df['E'] = 0

        # Find time-to-event columns
        time_cols = [col for col in df.columns if 'days_to' in col.lower()]
        death_cols = [col for col in time_cols if 'death' in col.lower()]
        followup_cols = [col for col in time_cols if 'followup' in col.lower()]

        # Populate T
        if death_cols:
            df['T'] = df[death_cols[0]]

        if followup_cols:
            df['T'] = df['T'].fillna(df[followup_cols[0]])

        # Populate E (event indicator)
        status_cols = [col for col in df.columns if 'vital' in col.lower() or 'status' in col.lower()]
        if status_cols:
            df['E'] = (df[status_cols[0]].str.upper() == 'DEAD').astype(int)

        # Remove records with missing T
        df = df.dropna(subset=['T'])
        df['T'] = df['T'].astype(float)

        logger.info(f"Dataset for Cox analysis: {df.shape}")
        logger.info(f"Event distribution: \n{df['E'].value_counts()}")

        return df

    def select_cox_features(self, df: pd.DataFrame, n_genes: int = 20) -> pd.DataFrame:
        """
        Select features for Cox model.
        For interpretability, use raw genes, not PCA components.
        """
        logger.info("Selecting features for Cox model...")

        # Select clinical features
        clinical_cols = []
        for col in df.columns:
            if 'clinical_' in col:
                # Check if numeric or can be numeric
                try:
                    pd.to_numeric(df[col], errors='coerce')
                    clinical_cols.append(col)
                except Exception:
                    continue

        logger.info(f"Selected {len(clinical_cols)} clinical features")

        # Select top genes by variance
        gene_cols = [col for col in df.columns if col.startswith('expr_')]
        if gene_cols:
            gene_var = df[gene_cols].var()
            top_genes = gene_var.nlargest(n_genes).index.tolist()
            logger.info(f"Selected top {len(top_genes)} genes by variance")
        else:
            top_genes = []

        return clinical_cols + top_genes

    def preprocess_cox_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare data for Cox model"""
        cox_df = df[['cancer_type', 'T', 'E']].copy()

        selected_features = self.select_cox_features(df)

        for col in selected_features:
            if col in df.columns:
                cox_df[col] = pd.to_numeric(df[col], errors='coerce')

        # Drop rows with missing T or E (mandatory for Cox model)
        cox_df = cox_df.dropna(subset=['T', 'E', 'cancer_type'])
        
        # For other features, remove completely empty columns and impute rest
        feature_cols = [col for col in cox_df.columns if col not in ['cancer_type', 'T', 'E']]
        
        if feature_cols:
            # Remove columns that are 100% NaN
            non_empty_cols = [col for col in feature_cols if cox_df[col].notna().sum() > 0]
            
            if non_empty_cols:
                from sklearn.impute import SimpleImputer
                imputer = SimpleImputer(strategy='median')
                cox_df[non_empty_cols] = imputer.fit_transform(cox_df[non_empty_cols])
                
                # Drop columns that couldn't be imputed (all NaN)
                cox_df = cox_df.drop(columns=[col for col in feature_cols if col not in non_empty_cols])

        logger.info(f"Cox dataset after cleaning: {cox_df.shape}")

        return cox_df

    def fit_univariate_models(self, cox_df: pd.DataFrame) -> pd.DataFrame:
        """Fit univariate Cox models for feature selection"""
        logger.info("\nFitting univariate Cox models...")

        feature_cols = [col for col in cox_df.columns
                       if col not in ['cancer_type', 'T', 'E']]

        results = []

        for feature in tqdm(feature_cols):
            try:
                cph = CoxPHFitter()
                cph.fit(
                    cox_df[[feature, 'T', 'E']],
                    duration_col='T',
                    event_col='E'
                )

                hr = np.exp(cph.params_[0])
                conf_int = np.exp(cph.confidence_intervals_)
                p_val = cph.summary['p']

                results.append({
                    'feature': feature,
                    'hazard_ratio': hr,
                    'ci_lower': conf_int.iloc[0, 0],
                    'ci_upper': conf_int.iloc[0, 1],
                    'p_value': p_val.values[0],
                    'c_index': cph.concordance_index_
                })
            except Exception as e:
                logger.warning(f"Failed to fit univariate model for {feature}: {e}")
                continue

        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('p_value')

        logger.info(f"\nTop 10 significant features (univariate):")
        logger.info(results_df.head(10).to_string())

        return results_df

    def fit_multivariate_model(self, cox_df: pd.DataFrame, max_features: int = 10):
        """Fit multivariate Cox model"""
        logger.info("\nFitting multivariate Cox model...")

        # Get univariate results for feature selection
        univariate_results = self.fit_univariate_models(cox_df)

        # Select top significant features
        significant_features = univariate_results[univariate_results['p_value'] < 0.05]['feature'].tolist()[:max_features]

        if len(significant_features) == 0:
            logger.warning("No significant features at p<0.05. Using top 5 features anyway.")
            significant_features = univariate_results['feature'].head(5).tolist()

        logger.info(f"Selected {len(significant_features)} features for multivariate model")

        # Prepare data
        model_data = cox_df[significant_features + ['T', 'E']].dropna()

        # Fit multivariate model
        cph = CoxPHFitter()
        cph.fit(model_data, duration_col='T', event_col='E')

        self.cox_global = cph

        logger.info("\nMultivariate Cox Model Summary:")
        logger.info(cph.summary)
        logger.info(f"Concordance Index: {cph.concordance_index_:.4f}")

        return cph, significant_features

    def fit_per_cancer_models(self, cox_df: pd.DataFrame):
        """Fit separate Cox models for each cancer type"""
        logger.info("\n" + "="*70)
        logger.info("FITTING PER-CANCER MODELS")
        logger.info("="*70)

        cancer_types = cox_df['cancer_type'].unique()

        for cancer in cancer_types:
            logger.info(f"\nFitting Cox model for {cancer}...")

            cancer_data = cox_df[cox_df['cancer_type'] == cancer].copy()

            # Get univariate results
            univariate_results = self.fit_univariate_models(cancer_data)

            # Select significant features (top 10 by p-value)
            significant_features = univariate_results[univariate_results['p_value'] < 0.05]['feature'].tolist()[:10]

            if len(significant_features) == 0:
                significant_features = univariate_results['feature'].head(5).tolist()

            # Prepare data for multivariate model (use only selected features to reduce collinearity)
            model_data = cancer_data[significant_features + ['T', 'E']].copy()
            
            # Only drop rows where T or E is missing (not the selected features, which have already been imputed)
            model_data = model_data.dropna(subset=['T', 'E'])
            
            if len(model_data) < 3:
                logger.warning(f"Insufficient samples for {cancer} after feature selection ({len(model_data)})")
                continue

            # Fit multivariate model with penalization to handle collinearity
            try:
                cph = CoxPHFitter(penalizer=0.1)  # L2 penalization to handle collinearity
                cph.fit(model_data, duration_col='T', event_col='E')
                self.cox_models[cancer] = cph
                logger.info(f"Concordance Index ({cancer}): {cph.concordance_index_:.4f}")

            except Exception as e:
                logger.warning(f"Multivariate Cox fit failed for {cancer}, using best univariate: {str(e)[:100]}")
                # Fallback: use the best univariate model
                if len(univariate_results) > 0:
                    best_feature = univariate_results.iloc[0]['feature']
                    model_data_univariate = cancer_data[[best_feature, 'T', 'E']].dropna()
                    if len(model_data_univariate) > 0:
                        cph_uni = CoxPHFitter()
                        cph_uni.fit(model_data_univariate, duration_col='T', event_col='E')
                        self.cox_models[cancer] = cph_uni
                        logger.info(f"Concordance Index ({cancer}, univariate): {cph_uni.concordance_index_:.4f}")
                        model_data = model_data_univariate
                    else:
                        logger.warning(f"Could not fit any model for {cancer}")
                        continue
                else:
                    continue

            # Save model
            model_path = ARTIFACTS_DIR / f'cox_model_{cancer}.joblib'
            joblib.dump(cph, model_path)
            logger.info(f"Saved model to {model_path}")

            self.metrics[cancer] = {
                'c_index': cph.concordance_index_,
                'n_samples': len(model_data),
                'n_events': model_data['E'].sum()
            }

    def plot_hazard_ratios(self, cph: CoxPHFitter, title: str = "Hazard Ratios"):
        """Plot forest plot of hazard ratios"""
        fig, ax = plt.subplots(figsize=(10, 8))

        # Extract hazard ratios and CI
        summary = cph.summary
        summary['exp_coef'] = np.exp(summary['coef'])
        summary['ci_lower'] = np.exp(summary['coef'] - 1.96 * summary['se(coef)'])
        summary['ci_upper'] = np.exp(summary['coef'] + 1.96 * summary['se(coef)'])

        # Sort by hazard ratio
        summary = summary.sort_values('exp_coef')

        # Plot
        y_pos = np.arange(len(summary))
        ax.errorbar(
            summary['exp_coef'],
            y_pos,
            xerr=[summary['exp_coef'] - summary['ci_lower'], summary['ci_upper'] - summary['exp_coef']],
            fmt='o',
            markersize=8,
            capsize=5,
            capthick=2
        )

        # Add vertical line at HR=1
        ax.axvline(x=1, color='red', linestyle='--', linewidth=2, alpha=0.7)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(summary.index)
        ax.set_xlabel('Hazard Ratio (95% CI)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xscale('log')
        ax.grid(axis='x', alpha=0.3)

        plt.tight_layout()
        return fig

    def plot_kaplan_meier(self, cox_df: pd.DataFrame, by_cancer: bool = True):
        """Plot Kaplan-Meier curves"""
        if by_cancer:
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            axes = axes.flatten()

            for idx, cancer in enumerate(['BRCA', 'LUAD', 'PRAD', 'all']):
                ax = axes[idx]

                if cancer == 'all':
                    data = cox_df
                    title = 'All Cancers'
                else:
                    data = cox_df[cox_df['cancer_type'] == cancer]
                    title = cancer

                if len(data) == 0:
                    continue

                kmf = KaplanMeierFitter()
                kmf.fit(data['T'], data['E'], label='All')
                kmf.plot_survival_function(ax=ax)

                ax.set_xlabel('Time (days)', fontsize=11)
                ax.set_ylabel('Survival Probability', fontsize=11)
                ax.set_title(f'{title} (n={len(data)}, events={data["E"].sum()})', fontsize=12)
                ax.grid(alpha=0.3)

            plt.tight_layout()
        else:
            fig, ax = plt.subplots(figsize=(10, 6))

            kmf = KaplanMeierFitter()
            kmf.fit(cox_df['T'], cox_df['E'])
            kmf.plot_survival_function(ax=ax)

            ax.set_xlabel('Time (days)', fontsize=12)
            ax.set_ylabel('Survival Probability', fontsize=12)
            ax.set_title(f'Kaplan-Meier Curve (n={len(cox_df)}, events={cox_df["E"].sum()})', fontsize=14)
            ax.grid(alpha=0.3)

            plt.tight_layout()

        return fig

    def run_analysis(self):
        """Execute complete Cox analysis pipeline"""

        logger.info("\n" + "="*70)
        logger.info("PHASE 4: COX PROPORTIONAL HAZARDS ANALYSIS")
        logger.info("="*70)

        # Load data
        df = self.load_data_with_survival_info()

        # Prepare Cox data
        cox_df = self.preprocess_cox_data(df)

        # Fit per-cancer models
        self.fit_per_cancer_models(cox_df)

        # Plot KM curves
        km_fig = self.plot_kaplan_meier(cox_df, by_cancer=True)
        km_fig.savefig(FIGURES_DIR / 'kaplan_meier_curves.png', dpi=300, bbox_inches='tight')
        logger.info("Saved Kaplan-Meier curves")

        # Save metrics summary
        metrics_df = pd.DataFrame(self.metrics).T
        metrics_df.to_csv(OUTPUTS_DIR / 'cox_model_metrics.csv')
        logger.info(f"\nCox Model Metrics:\n{metrics_df}")

        logger.info("\n" + "="*70)
        logger.info("PHASE 4 COMPLETE")
        logger.info("="*70)


def main():
    cox_analysis = CoxSurvivalAnalysis()
    cox_analysis.run_analysis()


if __name__ == '__main__':
    main()
