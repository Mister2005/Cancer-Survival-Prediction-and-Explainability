"""
Phase C: Counterfactual Explanations
Generates 'what-if' clinical scenarios by perturbing treatment assignments 
and biological pathway activation scores.
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import joblib
import json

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

class ClinicalCounterfactuals:
    def __init__(self):
        logger.info("Loading Causal T-Learner Model...")
        model_path = ARTIFACTS_DIR / 'causal_tlearner.joblib'
        if not model_path.exists():
            logger.error(f"Model not found at {model_path}. Please run Phase B (causal_model.py) first.")
            sys.exit(1)
        
        self.model = joblib.load(model_path)
        
        # Load scaler to know standard deviations for realistic perturbations
        self.scaler = joblib.load(ARTIFACTS_DIR / 'scaler.joblib')
        
    def load_data(self):
        logger.info("Loading test data for counterfactual generation...")
        test_path = PROCESSED_DIR / 'test_features.parquet'
        self.test_df = pd.read_parquet(test_path)
        
    def _predict_survival(self, X: pd.DataFrame, T: int) -> float:
        """Helper to get survival probability given X and T from the T-Learner"""
        # Ensure T is an integer for indexing the model list
        T = int(T)
        # model.models[0] is control, model.models[1] is treated
        return float(self.model.models[T].predict_proba(X)[:, 1][0])

    def generate_patient_counterfactuals(self, patient_idx: int, top_k_pathways: int = 3):
        """Generate counterfactual scenarios for a specific patient."""
        # 1. Extract patient baseline
        patient = self.test_df.iloc[[patient_idx]].copy()
        patient_id = patient.index[0]
        
        baseline_T = int(patient['treatment_pharmaceutical'].iloc[0])
        drop_cols = ['target', 'treatment_pharmaceutical', 'treatment_radiation']
        X_patient = patient.drop(columns=[c for c in drop_cols if c in patient.columns])
        
        baseline_prob = self._predict_survival(X_patient, baseline_T)
        
        scenarios = []
        scenarios.append({
            'scenario': 'Baseline',
            'treatment': baseline_T,
            'perturbed_feature': 'None',
            'perturbation_type': 'None',
            'survival_probability': baseline_prob,
            'probability_change': 0.0
        })
        
        # 2. Counterfactual: Flip Treatment
        flipped_T = 1 if baseline_T == 0 else 0
        flipped_prob = self._predict_survival(X_patient, flipped_T)
        scenarios.append({
            'scenario': 'Alternative Treatment',
            'treatment': flipped_T,
            'perturbed_feature': 'treatment_pharmaceutical',
            'perturbation_type': 'Flip',
            'survival_probability': flipped_prob,
            'probability_change': flipped_prob - baseline_prob
        })
        
        # 3. Counterfactual: Pathway Perturbations (Simulating Targeted Biological Drugs)
        # Identify highest and lowest pathways to perturb
        pathway_cols = [c for c in X_patient.columns if c.startswith('pathway_')]
        if pathway_cols:
            patient_pathways = X_patient[pathway_cols].iloc[0]
            
            # Pick pathways with high absolute activation (outliers) to normalize
            top_pathways = patient_pathways.abs().sort_values(ascending=False).head(top_k_pathways).index
            
            for pathway in top_pathways:
                # Simulate a drug that neutralizes the overactive/underactive pathway (brings it towards 0)
                # Or simply apply a standard +1.0 standard deviation shift
                
                # Scenario A: Increase pathway by 1 unit (approx 1 Std Dev since data is scaled)
                X_perturbed_up = X_patient.copy()
                X_perturbed_up[pathway] += 1.0
                prob_up = self._predict_survival(X_perturbed_up, baseline_T)
                scenarios.append({
                    'scenario': 'Targeted Pathway Induction',
                    'treatment': baseline_T,
                    'perturbed_feature': pathway,
                    'perturbation_type': '+1.0 SD',
                    'survival_probability': prob_up,
                    'probability_change': prob_up - baseline_prob
                })
                
                # Scenario B: Decrease pathway by 1 unit
                X_perturbed_down = X_patient.copy()
                X_perturbed_down[pathway] -= 1.0
                prob_down = self._predict_survival(X_perturbed_down, baseline_T)
                scenarios.append({
                    'scenario': 'Targeted Pathway Inhibition',
                    'treatment': baseline_T,
                    'perturbed_feature': pathway,
                    'perturbation_type': '-1.0 SD',
                    'survival_probability': prob_down,
                    'probability_change': prob_down - baseline_prob
                })
                
                # Scenario C: Alternative Treatment AND Pathway Inhibition
                prob_combined = self._predict_survival(X_perturbed_down, flipped_T)
                scenarios.append({
                    'scenario': 'Combination Therapy (Alt Trt + Inhibition)',
                    'treatment': flipped_T,
                    'perturbed_feature': pathway,
                    'perturbation_type': '-1.0 SD & Flip Treatment',
                    'survival_probability': prob_combined,
                    'probability_change': prob_combined - baseline_prob
                })
        
        return patient_id, pd.DataFrame(scenarios)

    def run_all(self, sample_size: int = 5):
        """Run counterfactuals for a subset of patients and save."""
        self.load_data()
        
        all_results = []
        # Sample patients randomly, or just take the first N
        indices = range(min(sample_size, len(self.test_df)))
        
        logger.info(f"Generating counterfactual scenarios for {len(indices)} patients...")
        
        for idx in indices:
            patient_id, df_scenarios = self.generate_patient_counterfactuals(idx)
            df_scenarios.insert(0, 'Patient_ID', patient_id)
            all_results.append(df_scenarios)
            
        final_df = pd.concat(all_results, ignore_index=True)
        
        out_path = OUTPUTS_DIR / 'counterfactual_scenarios.csv'
        final_df.to_csv(out_path, index=False)
        logger.info(f"Saved counterfactual scenarios to {out_path}")
        
        # Display an example
        example_patient = final_df['Patient_ID'].iloc[0]
        logger.info(f"\nExample scenarios for patient {example_patient}:\n" + 
                    final_df[final_df['Patient_ID'] == example_patient].to_string(index=False))

def main():
    cf = ClinicalCounterfactuals()
    cf.run_all(sample_size=5)

if __name__ == '__main__':
    main()
