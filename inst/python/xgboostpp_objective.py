# ==============================================================================
# FILE: xgboostpp_objective.py
# DESKRIPSI: Implementasi objektif XGBoost kustom untuk estimasi intensitas
#            proses titik spasial menggunakan log-likelihood Poisson berbobot.
# ==============================================================================

import numpy as np
import xgboost as xgb
from typing import Callable, Tuple

# Konstanta Global Penstabil Numerik
PRED_CLIP_MIN: float = -35.0
PRED_CLIP_MAX: float = 35.0
HESSIAN_MIN: float = 1e-10

def make_poisson_obj_xgb(vol_vec: np.ndarray) -> Callable:
    """
    Closure pembentuk fungsi objektif kustom XGBoost.
    Menginjeksi vektor bobot luasan Berman-Turner (vol_vec) ke dalam fungsi.
    """
    def poisson_obj(preds: np.ndarray, dtrain: xgb.DMatrix) -> Tuple[np.ndarray, np.ndarray]:
        preds_clipped = np.clip(preds, PRED_CLIP_MIN, PRED_CLIP_MAX)
        labels = dtrain.get_label()
        
        dummy_idx = np.where(labels <= 0)[0]
        event_idx = np.where(labels > 0)[0]
        
        grad = np.zeros_like(labels, dtype=np.float64)
        hess = np.zeros_like(labels, dtype=np.float64)
        
        # Kalkulasi Gradien dan Hessian untuk Event (y_i = 1/w_i)
        if len(event_idx) > 0:
            mu_ev = np.exp(preds_clipped[event_idx])
            grad[event_idx] = -1.0 + (mu_ev * vol_vec[event_idx])
            hess[event_idx] = mu_ev * vol_vec[event_idx]
            
        # Kalkulasi Gradien dan Hessian untuk Dummy (y_j = 0)
        if len(dummy_idx) > 0:
            mu_dm = np.exp(preds_clipped[dummy_idx])
            gh = mu_dm * vol_vec[dummy_idx]
            grad[dummy_idx] = gh
            hess[dummy_idx] = gh
            
        # Floor constraint untuk mencegah Hessian menjadi nol atau negatif
        hess = np.maximum(hess, HESSIAN_MIN)
            
        return grad, hess
        
    return poisson_obj

def make_poisson_metric_xgb(vol_vec: np.ndarray) -> Callable:
    """
    Closure pembentuk metrik evaluasi XGBoost (Negative Log-Likelihood).
    """
    def poisson_metric(preds: np.ndarray, dtrain: xgb.DMatrix) -> Tuple[str, float]:
        preds_clipped = np.clip(preds, PRED_CLIP_MIN, PRED_CLIP_MAX)
        labels = dtrain.get_label()
        event_idx = np.where(labels > 0)[0]
        
        # Hitung Log-Likelihood aktual
        suku_event = np.sum(preds_clipped[event_idx])
        suku_integral = np.sum(np.exp(preds_clipped) * vol_vec)
        ll = suku_event - suku_integral
        
        # XGBoost meminimalkan metrik, kembalikan Negative Log-Likelihood
        return 'poisson_nll', float(-ll)
        
    return poisson_metric

def train_xgbpp(dtrain: xgb.DMatrix, vol: np.ndarray, params: dict, num_boost_round: int = 150, **kwargs) -> xgb.Booster:
    """
    Fungsi wrapper tingkat tinggi untuk dieksekusi dari R via reticulate.
    """
    objective_func = make_poisson_obj_xgb(vol)
    eval_func = make_poisson_metric_xgb(vol)

    model = xgb.train(
        params=params.copy(),
        dtrain=dtrain,
        obj=objective_func,
        custom_metric=eval_func,
        num_boost_round=num_boost_round,
        maximize=False,
        **kwargs
    )
    
    return model
