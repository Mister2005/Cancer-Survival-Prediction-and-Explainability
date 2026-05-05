"""
Phase 5: XGBoost Classification Model
Trains XGBoost for binary 5-year survival prediction with hyperparameter tuning
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Dict, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import xgboost as xgb
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, roc_curve, auc, confusion_matrix, classification_report,
    precision_recall_curve, f1_score, matthews_corrcoef
)
import optuna
from optuna.pruners import MedianPruner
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

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Hyperparameter tuning parameters
N_TRIALS = 50
RANDOM_SEED = 42


class XGBoostClassifier:
    """XGBoost model for binary 5-year survival prediction"""

    def __init__(self):
        self.model = None
        self.best_params = None
        self.best_trial = None
        self.cv_scores = {}
        self.metrics = {}

    def load_preprocessed_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Load preprocessed train/test data from Phase 3"""
        train_path = PROCESSED_DIR / 'train_features.parquet'
        test_path = PROCESSED_DIR / 'test_features.parquet'

        if not train_path.exists() or not test_path.exists():
            logger.error("Preprocessed data not found. Run Phase 3 first.")
            sys.exit(1)

        logger.info("Loading preprocessed data...")

        train_data = pd.read_parquet(train_path)
        test_data = pd.read_parquet(test_path)

        X_train = train_data.drop(columns=['target'])
        y_train = train_data['target']

        X_test = test_data.drop(columns=['target'])
        y_test = test_data['target']

        logger.info(f"Train data: {X_train.shape}")
        logger.info(f"Test data: {X_test.shape}")
        logger.info(f"Train label distribution:\n{y_train.value_counts()}")
        logger.info(f"Test label distribution:\n{y_test.value_counts()}")

        return X_train, X_test, y_train, y_test

    def train_baseline_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> xgb.XGBClassifier:
        """Train baseline Logistic Regression for comparison"""
        from sklearn.linear_model import LogisticRegression

        logger.info("\n" + "="*70)
        logger.info("TRAINING BASELINE MODEL (Logistic Regression)")
        logger.info("="*70)

        baseline = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
        baseline.fit(X_train, y_train)

        joblib.dump(baseline, ARTIFACTS_DIR / 'baseline_model.joblib')

        return baseline

    def objective(self, trial: optuna.Trial, X_train: pd.DataFrame, y_train: pd.Series) -> float:
        """Objective function for Optuna hyperparameter optimization"""

        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'gamma': trial.suggest_float('gamma', 0, 5),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
            'random_state': RANDOM_SEED,
            'verbosity': 0,
        }

        # Handle class imbalance
        n_pos = (y_train == 1).sum()
        n_neg = (y_train == 0).sum()
        params['scale_pos_weight'] = n_neg / n_pos

        # Train with cross-validation
        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        scores = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train)):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

            model = xgb.XGBClassifier(**params)
            # Train without early stopping (compatible with current XGBoost)
            model.fit(X_tr, y_tr, verbose=False)

            y_pred_proba = model.predict_proba(X_val)[:, 1]
            auc_score = roc_auc_score(y_val, y_pred_proba)
            scores.append(auc_score)

        return np.mean(scores)

    def hyperparameter_tuning(self, X_train: pd.DataFrame, y_train: pd.Series):
        """Perform Bayesian hyperparameter optimization"""

        logger.info("\n" + "="*70)
        logger.info("HYPERPARAMETER TUNING WITH OPTUNA")
        logger.info("="*70)
        logger.info(f"Running {N_TRIALS} trials...")

        # Create study
        study = optuna.create_study(
            direction='maximize',
            pruner=MedianPruner(n_startup_trials=10),
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED)
        )

        # Optimize
        study.optimize(
            lambda trial: self.objective(trial, X_train, y_train),
            n_trials=N_TRIALS,
            show_progress_bar=True
        )

        # Get best trial
        self.best_trial = study.best_trial
        self.best_params = study.best_params

        logger.info(f"\nBest Trial: {self.best_trial.number}")
        logger.info(f"Best AUC (CV): {self.best_trial.value:.4f}")
        logger.info(f"Best Parameters:\n{self.best_params}")

        # Save study results
        trials_df = study.trials_dataframe()
        trials_df.to_csv(OUTPUTS_DIR / 'optuna_trials.csv', index=False)
        logger.info(f"Saved optimization trials to {OUTPUTS_DIR / 'optuna_trials.csv'}")

        return self.best_params

    def train_final_model(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        params: Dict
    ) -> xgb.XGBClassifier:
        """Train final model with best hyperparameters"""

        logger.info("\n" + "="*70)
        logger.info("TRAINING FINAL XGBOOST MODEL")
        logger.info("="*70)

        # Add scale_pos_weight for class imbalance
        n_pos = (y_train == 1).sum()
        n_neg = (y_train == 0).sum()
        params['scale_pos_weight'] = n_neg / n_pos

        params.update({
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'random_state': RANDOM_SEED,
            'verbosity': 0,
        })

        # Train model
        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train, verbose=False)

        self.model = model

        # Save model
        model_path = ARTIFACTS_DIR / 'xgboost_model.joblib'
        joblib.dump(model, model_path)
        logger.info(f"Saved model to {model_path}")

        return model

    def evaluate_model(
        self,
        model: xgb.XGBClassifier,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_name: str = 'XGBoost'
    ) -> Dict:
        """Evaluate model performance on test set"""

        logger.info(f"\nEvaluating {model_name} model...")

        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        # Metrics
        auc = roc_auc_score(y_test, y_pred_proba)
        f1 = f1_score(y_test, y_pred)
        mcc = matthews_corrcoef(y_test, y_pred)

        report = classification_report(y_test, y_pred, output_dict=True)

        metrics = {
            'auc_roc': auc,
            'f1_score': f1,
            'mcc': mcc,
            'accuracy': report['accuracy'],
            'precision_0': report['0']['precision'],
            'recall_0': report['0']['recall'],
            'precision_1': report['1']['precision'],
            'recall_1': report['1']['recall'],
            'model_name': model_name
        }

        logger.info(f"\n{model_name} Metrics:")
        logger.info(f"  AUC-ROC: {auc:.4f}")
        logger.info(f"  F1-Score: {f1:.4f}")
        logger.info(f"  MCC: {mcc:.4f}")
        logger.info(f"  Accuracy: {report['accuracy']:.4f}")

        return metrics, y_pred, y_pred_proba

    def plot_roc_curves(self, metrics_list: list, X_test: pd.DataFrame, y_test: pd.Series):
        """Plot ROC curves for comparison"""
        fig, ax = plt.subplots(figsize=(10, 8))

        for metrics, model in metrics_list:
            fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:, 1])
            auc_score = metrics['auc_roc']
            ax.plot(fpr, tpr, linewidth=2, label=f"{metrics['model_name']} (AUC={auc_score:.3f})")

        ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier')
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11, loc='lower right')
        ax.grid(alpha=0.3)

        plt.tight_layout()
        return fig

    def plot_feature_importance(self, model: xgb.XGBClassifier, top_n: int = 20):
        """Plot top feature importances"""
        fig, ax = plt.subplots(figsize=(10, 8))

        importance = model.feature_importances_
        feature_names = model.get_booster().feature_names
        indices = np.argsort(importance)[-top_n:]

        ax.barh(range(len(indices)), importance[indices], align='center')
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([feature_names[i] for i in indices])
        ax.set_xlabel('Feature Importance', fontsize=12)
        ax.set_title(f'Top {top_n} Feature Importances', fontsize=14, fontweight='bold')

        plt.tight_layout()
        return fig

    def run_training_pipeline(self):
        """Execute complete training pipeline"""

        logger.info("\n" + "="*70)
        logger.info("PHASE 5: XGBOOST CLASSIFICATION")
        logger.info("="*70)

        # Load data
        X_train, X_test, y_train, y_test = self.load_preprocessed_data()

        # Train baseline
        baseline = self.train_baseline_model(X_train, y_train)
        baseline_metrics, _, baseline_proba = self.evaluate_model(
            baseline, X_test, y_test, 'Logistic Regression'
        )

        # Hyperparameter tuning
        best_params = self.hyperparameter_tuning(X_train, y_train)

        # Train final model
        model = self.train_final_model(X_train, y_train, best_params)
        xgb_metrics, xgb_pred, xgb_proba = self.evaluate_model(
            model, X_test, y_test, 'XGBoost'
        )

        # Plot comparisons
        roc_fig = self.plot_roc_curves(
            [(baseline_metrics, baseline), (xgb_metrics, model)],
            X_test, y_test
        )
        roc_fig.savefig(FIGURES_DIR / 'roc_curves_comparison.png', dpi=300, bbox_inches='tight')
        logger.info("Saved ROC curves")

        # Plot feature importance
        feat_fig = self.plot_feature_importance(model, top_n=20)
        feat_fig.savefig(FIGURES_DIR / 'feature_importance.png', dpi=300, bbox_inches='tight')
        logger.info("Saved feature importance plot")

        # Save metrics comparison
        metrics_comparison = pd.DataFrame([baseline_metrics, xgb_metrics])
        metrics_comparison.to_csv(OUTPUTS_DIR / 'model_comparison.csv', index=False)
        logger.info(f"\nModel Comparison:\n{metrics_comparison}")

        logger.info("\n" + "="*70)
        logger.info("PHASE 5 COMPLETE")
        logger.info("="*70)


def main():
    xgb_classifier = XGBoostClassifier()
    xgb_classifier.run_training_pipeline()


if __name__ == '__main__':
    main()
