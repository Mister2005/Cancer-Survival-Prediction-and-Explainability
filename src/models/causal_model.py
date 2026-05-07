"""
Phase B: Causal Machine Learning (Individual Treatment Effect)
Uses T-Learner to estimate survival probabilities under different treatment regimens.
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import joblib
import json

from econml.metalearners import TLearner
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV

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
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


class CausalSurvivalModel:
    def __init__(self):
        # We use a T-Learner with XGBoost classifiers for both control and treated models.
        # Calibrated classifiers ensure output probabilities are well-calibrated for survival likelihoods.
        self.model = TLearner(
            models=CalibratedClassifierCV(XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42), method='isotonic')
        )

    def load_data(self):
        logger.info("Loading preprocessed data for Causal ML...")
        train_path = PROCESSED_DIR / 'train_features.parquet'
        test_path = PROCESSED_DIR / 'test_features.parquet'

        if not train_path.exists() or not test_path.exists():
            logger.error("Preprocessed data not found. Run Phase A (preprocess.py) first.")
            sys.exit(1)

        self.train_df = pd.read_parquet(train_path)
        self.test_df = pd.read_parquet(test_path)
        logger.info(f"Train shape: {self.train_df.shape}, Test shape: {self.test_df.shape}")

    def prepare_data(self, df):
        # Target
        Y = df['target'].values
        # Treatment: Combine radiation and pharmaceutical into a single general 'Treatment'
        # Or isolate just pharmaceutical. We'll use pharmaceutical for clinical relevance.
        T = df['treatment_pharmaceutical'].values

        # Confounders: Everything else (clinical, pathways, mutations) EXCEPT target and treatments
        drop_cols = ['target', 'treatment_pharmaceutical', 'treatment_radiation']
        X = df.drop(columns=[c for c in drop_cols if c in df.columns])

        return X, T, Y

    def train(self):
        logger.info("Preparing data for T-Learner...")
        X_train, T_train, Y_train = self.prepare_data(self.train_df)

        logger.info(f"Training T-Learner on {len(X_train)} samples. Treated: {T_train.sum()}, Control: {len(T_train) - T_train.sum()}")
        self.model.fit(Y_train, T_train, X=X_train)
        logger.info("Training complete.")

        joblib.dump(self.model, ARTIFACTS_DIR / 'causal_tlearner.joblib')
        logger.info("Saved Causal T-Learner model to artifacts.")

    def evaluate_and_save(self):
        logger.info("Evaluating Causal Effects on test set...")
        X_test, T_test, Y_test = self.prepare_data(self.test_df)

        # Calculate Individual Treatment Effect (ITE)
        # ITE = P(Survival | T=1) - P(Survival | T=0)
        ite = self.model.effect(X_test)
        
        # We can also get the marginal effects (CATE)
        cate = np.mean(ite)
        logger.info(f"Average Treatment Effect (ATE) on test set: {cate:.4f}")

        # Save individual predictions
        # effect() normally gives the difference in probability.
        # But we also want the absolute probabilities to build survival curves.
        
        # EconML TLearner models list:
        # model.models[0] -> control model
        # model.models[1] -> treated model
        
        prob_control = self.model.models[0].predict_proba(X_test)[:, 1]
        prob_treated = self.model.models[1].predict_proba(X_test)[:, 1]

        results_df = pd.DataFrame({
            'Patient_ID': self.test_df.index,
            'Actual_Treatment': T_test,
            'Actual_Survival': Y_test,
            'Prob_Survival_Control': prob_control,
            'Prob_Survival_Treated': prob_treated,
            'Individual_Treatment_Effect': prob_treated - prob_control
        })

        out_path = OUTPUTS_DIR / 'causal_effects.csv'
        results_df.to_csv(out_path, index=False)
        logger.info(f"Saved patient-level causal effects to {out_path}")

        # Summary for dashboard
        summary = {
            'ATE': float(cate),
            'Positive_Effect_Count': int((results_df['Individual_Treatment_Effect'] > 0).sum()),
            'Negative_Effect_Count': int((results_df['Individual_Treatment_Effect'] < 0).sum()),
            'Max_Benefit': float(results_df['Individual_Treatment_Effect'].max()),
            'Max_Harm': float(results_df['Individual_Treatment_Effect'].min())
        }

        with open(OUTPUTS_DIR / 'causal_summary.json', 'w') as f:
            json.dump(summary, f, indent=4)
        logger.info("Saved causal summary to JSON.")

def main():
    causal_model = CausalSurvivalModel()
    causal_model.load_data()
    causal_model.train()
    causal_model.evaluate_and_save()

if __name__ == '__main__':
    main()
