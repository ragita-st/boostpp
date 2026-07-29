# ==============================================================================
# FILE: catboostpp_objective.py
# DESKRIPSI: Implementasi objektif CatBoost kustom untuk estimasi intensitas
#            proses titik spasial menggunakan log-likelihood Poisson berbobot.
# ==============================================================================

import numpy as np
from typing import List, Tuple

class SpatialPoissonObjective:
    """
    Fungsi kerugian (loss function) CatBoost kustom untuk Spatial Point Process.
    Meminimalkan: L = Σ_i w_i * [exp(phi_i) - y_i * phi_i]
    """

    PHI_CLIP_MIN: float = -35.0
    PHI_CLIP_MAX: float = 35.0
    HESSIAN_MIN: float = 1e-10

    def calc_ders_range(
        self,
        approxes: List[float],
        targets: List[float],
        weights: List[float]
    ) -> List[Tuple[float, float]]:
        """
        Hitung turunan pertama (gradien) dan kedua (hessian) dari fungsi kerugian.
        CatBoost meminimalkan loss, sehingga gradien direpresentasikan sebagai 
        arah langkah negatif.
        """
        n = len(approxes)
        phi = np.asarray(approxes, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        
        if weights is not None:
            w = np.asarray(weights, dtype=np.float64)
        else:
            w = np.ones(n, dtype=np.float64)

        # Kliping numerik untuk mencegah overflow/underflow pada eksponensial
        phi_clipped = np.clip(phi, self.PHI_CLIP_MIN, self.PHI_CLIP_MAX)
        lambda_hat = np.exp(phi_clipped)

        # Gradien: w_i * (lambda_hat_i - y_i)
        # Hessian: w_i * lambda_hat_i
        der1 = w * (lambda_hat - y)
        der2 = np.maximum(w * lambda_hat, self.HESSIAN_MIN)

        return list(zip(der1.tolist(), der2.tolist()))

    def is_max_optimal(self) -> bool:
        return False


class SpatialPoissonMetric:
    """
    Metrik evaluasi CatBoost kustom: Negative Log-Likelihood Poisson spasial.
    Digunakan untuk pemantauan performa saat proses training.
    """

    PHI_CLIP_MIN: float = -35.0
    PHI_CLIP_MAX: float = 35.0

    def get_final_error(self, error: float, weight: float) -> float:
        denom = max(weight, 1e-38)
        return error / denom

    def is_max_optimal(self) -> bool:
        # Mengembalikan True karena kita merepresentasikan nilai yang ingin dimaksimalkan (Log-Lik)
        return True

    def evaluate(
        self,
        approxes: List[List[float]],
        target: List[float],
        weight: List[float]
    ) -> Tuple[float, float]:
        phi = np.asarray(approxes[0], dtype=np.float64)
        y = np.asarray(target, dtype=np.float64)
        w = np.asarray(weight, dtype=np.float64)

        phi_clipped = np.clip(phi, self.PHI_CLIP_MIN, self.PHI_CLIP_MAX)
        
        # Log-likelihood per titik: w_i * [y_i * phi_i - exp(phi_i)]
        pll_per_titik = w * (y * phi_clipped - np.exp(phi_clipped))

        error_sum = float(np.sum(pll_per_titik))
        total_weight = float(np.sum(w))

        return error_sum, total_weight
