"""
Phase 6: SHAP Explainability Analysis
Generates SHAP values and interpretable explanations for predictions
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import shap
import xgboost as xgb
import joblib

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration
DATA_DIR = Path(__file__).parent.parent.parent / 'data'
PROCESSED_DIR = DATA_DIR / 'processed'
ARTIFACTS_DIR = Path(__file__).parent.parent.parent / 'artifacts'
OUTPUTS_DIR = Path(__file__).parent.parent.parent / 'outputs'
FIGURES_DIR = OUTPUTS_DIR / 'figures'

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


class SHAPExplainability:
    """SHAP-based model explainability analysis"""

    def __init__(self):
        self.explainer = None
        self.shap_values = None
        self.test_data = None
        self.test_labels = None
        self.model = None
        self.expected_value = None
        self.feature_names = None
        self.X_shap = None

    def _sanitize_xgboost_base_score(self, model: xgb.XGBClassifier) -> xgb.XGBClassifier:
        """Fix base_score format so SHAP can parse XGBoost configs"""
        try:
            booster = model.get_booster()
        except Exception:
            return model

        try:
            config = json.loads(booster.save_config())
            learner = config.get("learner", {})
            params = learner.get("learner_model_param", {})
            base_score = params.get("base_score")
            if isinstance(base_score, str) and base_score.startswith("[") and base_score.endswith("]"):
                base_score_value = float(base_score.strip("[]"))
                params["base_score"] = str(base_score_value)
                booster.load_config(json.dumps(config))
        except Exception as e:
            logger.warning(f"Could not sanitize base_score for SHAP: {e}")

        return model

    def load_data_and_model(self) -> Tuple[pd.DataFrame, pd.Series, xgb.XGBClassifier]:
        """Load test data and trained model"""
        logger.info("Loading preprocessed test data and model...")

        # Load test data
        test_path = PROCESSED_DIR / 'test_features.parquet'
        if not test_path.exists():
            logger.error("Test data not found. Run Phase 3 first.")
            sys.exit(1)

        test_data = pd.read_parquet(test_path)
        self.test_labels = test_data['target'].copy()
        X_test = test_data.drop(columns=['target'])

        # Load model
        model_path = ARTIFACTS_DIR / 'xgboost_model.joblib'
        if not model_path.exists():
            logger.error("XGBoost model not found. Run Phase 5 first.")
            sys.exit(1)

        model = joblib.load(model_path)

        logger.info(f"Test data shape: {X_test.shape}")
        logger.info(f"Model loaded: {model}")

        self.test_data = X_test
        self.model = model

        return X_test, self.test_labels, model

    def compute_shap_values(self, X_test: pd.DataFrame, model: xgb.XGBClassifier):
        """Compute SHAP values using TreeExplainer"""
        logger.info("\nComputing SHAP values...")
        X_shap = X_test.select_dtypes(include=[np.number]).copy()
        dropped_cols = set(X_test.columns) - set(X_shap.columns)
        if dropped_cols:
            logger.info(f"Dropping non-numeric columns for SHAP: {sorted(dropped_cols)}")

        self.feature_names = X_shap.columns.tolist()
        self.X_shap = X_shap

        model = self._sanitize_xgboost_base_score(model)

        try:
            self.explainer = shap.TreeExplainer(model)
            shap_values = self.explainer.shap_values(X_shap)
        except Exception as e:
            logger.warning(f"TreeExplainer failed: {str(e)[:200]}. Falling back to KernelExplainer.")
            background = X_shap.sample(min(100, len(X_shap)), random_state=42)
            predict_fn = lambda data: model.predict_proba(data)
            self.explainer = shap.KernelExplainer(predict_fn, background)
            shap_values = self.explainer.shap_values(X_shap)

        if isinstance(shap_values, list):
            self.shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            self.shap_values = shap_values[:, :, 1] if shap_values.shape[-1] > 1 else shap_values[:, :, 0]
        else:
            self.shap_values = shap_values

        expected_value = None
        if self.explainer is not None:
            expected_value = self.explainer.expected_value
            if isinstance(expected_value, (list, np.ndarray)):
                expected_value = expected_value[1] if len(expected_value) > 1 else expected_value[0]

        self.expected_value = expected_value

        logger.info(f"SHAP values shape: {self.shap_values.shape}")

        shap_df = pd.DataFrame(
            self.shap_values,
            columns=self.feature_names,
            index=X_shap.index
        )
        shap_df.to_csv(OUTPUTS_DIR / 'shap_values.csv')
        logger.info(f"Saved SHAP values to {OUTPUTS_DIR / 'shap_values.csv'}")

        return self.shap_values

    def plot_global_importance(self, X_test: pd.DataFrame, top_n: int = 20):
        """Plot SHAP summary plot (global feature importance)"""
        logger.info("\nGenerating global feature importance plot...")

        fig, ax = plt.subplots(figsize=(12, 8))

        # Summary plot (mean absolute SHAP values)
        shap.summary_plot(
            self.shap_values,
            X_test,
            plot_type='bar',
            max_display=top_n,
            show=False
        )

        plt.title(f'SHAP Global Feature Importance (Top {top_n})', fontsize=14, fontweight='bold', pad=20)
        plt.xlabel('Mean |SHAP value|', fontsize=12)
        plt.tight_layout()

        return fig

    def plot_beeswarm_plot(self, X_test: pd.DataFrame, top_n: int = 20):
        """Plot SHAP beeswarm plot showing feature-value relationships"""
        logger.info("Generating SHAP beeswarm plot...")

        # Mean absolute SHAP values
        mean_abs_shap = np.abs(self.shap_values).mean(axis=0)
        indices = np.argsort(mean_abs_shap)[-top_n:]

        fig, ax = plt.subplots(figsize=(12, 10))

        shap.summary_plot(
            self.shap_values[:, indices],
            X_test.iloc[:, indices],
            plot_type='scatter',
            max_display=top_n,
            show=False
        )

        plt.title(f'SHAP Values vs Feature Values (Top {top_n})', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()

        return fig

    def analyze_cancer_specific_features(self, X_test: pd.DataFrame, combined_df: pd.DataFrame):
        """Identify top features for each cancer type"""
        logger.info("\nAnalyzing cancer-specific features...")

        # Get cancer type for each sample
        cancer_types = []
        for idx in X_test.index:
            # Try to find cancer type in combined dataset
            if idx in combined_df.index:
                cancer_types.append(combined_df.loc[idx, 'cancer_type'])
            else:
                cancer_types.append('Unknown')

        cancer_series = pd.Series(cancer_types, index=X_test.index, name='cancer_type')

        # Analyze per cancer type
        results = {}

        for cancer in ['BRCA', 'LUAD', 'PRAD']:
            mask = cancer_series == cancer
            if mask.sum() == 0:
                continue

            cancer_shap = np.abs(self.shap_values[mask.values]).mean(axis=0)
            feature_names = np.array(self.feature_names or X_test.columns.tolist())

            top_indices = np.argsort(cancer_shap)[-10:][::-1]
            top_features = feature_names[top_indices]
            top_values = cancer_shap[top_indices]

            results[cancer] = pd.DataFrame({
                'feature': top_features,
                'mean_abs_shap': top_values
            })

            logger.info(f"\nTop features for {cancer}:")
            logger.info(results[cancer].to_string(index=False))

        return results

    def plot_individual_explanations(self, X_test: pd.DataFrame, sample_idx: int = 0):
        """Generate SHAP explanation for a specific patient"""
        logger.info(f"\nGenerating explanation for sample {sample_idx}...")

        # Skip individual explanations if we don't have a real SHAP explainer
        if self.explainer is None or self.expected_value is None:
            logger.info("Skipping waterfall plot (explainer not available)")
            return None

        fig, ax = plt.subplots(figsize=(12, 8))

        # Waterfall plot - only works with real SHAP explainer
        shap.plots.waterfall(
            shap.Explanation(
                values=self.shap_values[sample_idx],
                base_values=self.expected_value,
                data=X_test.iloc[sample_idx].values,
                feature_names=self.feature_names or X_test.columns.tolist()
            ),
            max_display=15,
            show=False
        )

        plt.title(f'SHAP Waterfall Plot - Sample {sample_idx}', fontsize=14, fontweight='bold')
        plt.tight_layout()

        return fig

    def plot_force_plot(self, X_test: pd.DataFrame, sample_indices: list = None):
        """Create force plots for multiple samples"""
        if self.explainer is None or self.expected_value is None:
            logger.info("Skipping force plot (explainer not available)")
            return None

        if sample_indices is None:
            sample_indices = range(min(5, len(X_test)))

        logger.info(f"Generating force plots for {len(sample_indices)} samples...")

        force_plot = shap.force_plot(
            self.expected_value,
            self.shap_values[sample_indices],
            X_test.iloc[sample_indices],
            plot_type='matplotlib',
            show=False
        )

        return force_plot

    def plot_dependence_plots(self, X_test: pd.DataFrame, top_n: int = 5):
        """Plot SHAP dependence for top features"""
        logger.info(f"Generating dependence plots for top {top_n} features...")

        # Get top features
        mean_abs_shap = np.abs(self.shap_values).mean(axis=0)
        top_indices = np.argsort(mean_abs_shap)[-top_n:][::-1]

        fig, axes = plt.subplots(top_n, 2, figsize=(14, 4*top_n))
        if top_n == 1:
            axes = axes.reshape(1, -1)

        for idx, (ax_row, feat_idx) in enumerate(zip(axes, top_indices)):
            feature_name = X_test.columns[feat_idx]
            feature_values = X_test.iloc[:, feat_idx]

            # Dependence plot
            ax = ax_row[0]
            ax.scatter(
                feature_values,
                self.shap_values[:, feat_idx],
                alpha=0.5,
                s=20
            )
            ax.set_xlabel(feature_name, fontsize=11)
            ax.set_ylabel('SHAP Value', fontsize=11)
            ax.set_title(f'Dependence: {feature_name}', fontsize=12)
            ax.grid(alpha=0.3)

            # Violin plot
            ax = ax_row[1]
            # Bin feature into terciles
            try:
                terciles = pd.qcut(feature_values, q=3, duplicates='drop')
                shap_by_tercile = [
                    self.shap_values[terciles == t, feat_idx]
                    for t in terciles.unique()
                ]
                ax.violinplot(shap_by_tercile, positions=range(len(shap_by_tercile)))
                ax.set_xlabel(f'{feature_name} (terciles)', fontsize=11)
                ax.set_ylabel('SHAP Value', fontsize=11)
                ax.set_title(f'SHAP Distribution: {feature_name}', fontsize=12)
                ax.grid(alpha=0.3)
            except ValueError:
                ax.text(0.5, 0.5, 'Insufficient variation', ha='center', va='center')
                ax.set_axis_off()

        plt.tight_layout()
        return fig

    def generate_text_explanations(self, X_test: pd.DataFrame, n_samples: int = 5):
        """Generate plain English explanations for predictions"""
        logger.info(f"\nGenerating text explanations for {n_samples} samples...")

        explanations = []

        for idx in range(min(n_samples, len(X_test))):
            sample = X_test.iloc[idx]
            shap_vals = self.shap_values[idx]
            pred_proba = self.model.predict_proba(X_test.iloc[[idx]])[0, 1]

            # Top positive and negative contributors
            top_positive_idx = np.argsort(shap_vals)[-3:][::-1]
            top_negative_idx = np.argsort(shap_vals)[:3]

            explanation = {
                'sample_id': idx,
                'predicted_survival_prob': pred_proba,
                'risk_group': 'High' if pred_proba < 0.4 else ('Medium' if pred_proba < 0.6 else 'Low'),
                'top_positive_features': [
                    {
                        'feature': (self.feature_names or X_test.columns.tolist())[i],
                        'value': sample.iloc[i],
                        'shap_value': shap_vals[i]
                    }
                    for i in top_positive_idx
                ],
                'top_negative_features': [
                    {
                        'feature': (self.feature_names or X_test.columns.tolist())[i],
                        'value': sample.iloc[i],
                        'shap_value': shap_vals[i]
                    }
                    for i in top_negative_idx
                ]
            }

            explanations.append(explanation)

            # Print readable explanation
            logger.info(f"\n--- Sample {idx} ---")
            logger.info(f"Predicted Survival Probability: {pred_proba:.1%}")
            logger.info(f"Risk Group: {explanation['risk_group']}")
            logger.info("Top contributors to LOWER survival probability:")
            for feat in explanation['top_negative_features']:
                logger.info(f"  - {feat['feature']}: {feat['value']:.2f} (SHAP: {feat['shap_value']:.3f})")
            logger.info("Top contributors to HIGHER survival probability:")
            for feat in explanation['top_positive_features']:
                logger.info(f"  - {feat['feature']}: {feat['value']:.2f} (SHAP: {feat['shap_value']:.3f})")

        return explanations

    def run_explainability_analysis(self):
        """Execute complete SHAP analysis pipeline"""

        logger.info("\n" + "="*70)
        logger.info("PHASE 6: SHAP EXPLAINABILITY ANALYSIS")
        logger.info("="*70)

        # Load data and model
        X_test, y_test, model = self.load_data_and_model()

        # Compute SHAP values
        shap_values = self.compute_shap_values(X_test, model)
        X_test = self.X_shap if self.X_shap is not None else X_test

        # Global importance
        logger.info("\nPlotting global feature importance...")
        fig1 = self.plot_global_importance(X_test, top_n=20)
        fig1.savefig(FIGURES_DIR / 'shap_global_importance.png', dpi=300, bbox_inches='tight')
        logger.info("Saved global importance plot")

        # Beeswarm plot
        logger.info("\nPlotting SHAP beeswarm...")
        fig2 = self.plot_beeswarm_plot(X_test, top_n=15)
        fig2.savefig(FIGURES_DIR / 'shap_beeswarm.png', dpi=300, bbox_inches='tight')
        logger.info("Saved beeswarm plot")

        # Load combined data for cancer type analysis
        combined_path = PROCESSED_DIR / 'combined_dataset.csv'
        if combined_path.exists():
            combined_df = pd.read_csv(combined_path, index_col=0, low_memory=False)
            cancer_features = self.analyze_cancer_specific_features(X_test, combined_df)

            # Save cancer-specific results
            for cancer, features_df in cancer_features.items():
                features_df.to_csv(OUTPUTS_DIR / f'shap_top_features_{cancer}.csv', index=False)

        # Individual explanations
        logger.info("\nPlotting individual explanations...")
        fig3 = self.plot_individual_explanations(X_test, sample_idx=0)
        if fig3 is not None:
            fig3.savefig(FIGURES_DIR / 'shap_waterfall_sample0.png', dpi=300, bbox_inches='tight')
            logger.info("Saved waterfall plot")

        # Dependence plots
        logger.info("\nPlotting dependence plots...")
        fig4 = self.plot_dependence_plots(X_test, top_n=5)
        fig4.savefig(FIGURES_DIR / 'shap_dependence_plots.png', dpi=300, bbox_inches='tight')
        logger.info("Saved dependence plots")

        # Generate text explanations
        explanations = self.generate_text_explanations(X_test, n_samples=5)

        logger.info("\n" + "="*70)
        logger.info("PHASE 6 COMPLETE")
        logger.info("="*70)


def main():
    shap_analysis = SHAPExplainability()
    shap_analysis.run_explainability_analysis()


if __name__ == '__main__':
    main()
