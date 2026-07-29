# ==============================================================================
# FILE: metrics.R
# DESKRIPSI: S3 method summary untuk menghitung evaluasi statistik
#            (Log-Likelihood dan BIC spasial).
# ==============================================================================

#' Summary of BoostPP Model
#'
#' @param object Objek model berkelas `boostpp_model`.
#' @param data Objek `boostpp_data` yang digunakan saat training (untuk evaluasi in-sample).
#' @param ... Argumen tambahan.
#'
#' @export
summary.boostpp_model <- function(object, data, ...) {

  if (!inherits(data, "boostpp_data")) {
    stop("Argumen 'data' harus diisi dengan objek 'boostpp_data' yang digunakan saat training.")
  }

  # 1. Inferensi Ulang pada Titik Kuadratur Training
  X_py <- reticulate::r_to_py(data$X)
  F_delta_py <- object$model$predict(X_py)
  F_delta <- as.numeric(reticulate::py_to_r(F_delta_py))

  F_total <- object$data_metadata$baseline_val + F_delta
  lambda_hat <- exp(F_total)

  # 2. Kalkulasi Log-Likelihood Berman-Turner
  w <- data$weight
  is_event <- data$is_event

  # LL = Sum_event(log(lambda)) - Integral(lambda * ds)
  # Mengingat F_total adalah log(lambda)
  ll_val <- sum(F_total[is_event]) - sum(w * lambda_hat)

  # 3. Kalkulasi Degrees of Freedom (nu) & BIC
  # Untuk Oblivious Trees: K_trees * 2^Depth
  iterasi <- object$params$iterations
  kedalaman <- object$params$depth
  nu <- iterasi * (2^kedalaman)

  N_quad <- length(data$y)
  bic_val <- -2 * ll_val + nu * log(N_quad)

  # Susun Hasil
  res <- list(
    engine = toupper(object$engine),
    hyperparams = object$params,
    log_likelihood = ll_val,
    degrees_of_freedom = nu,
    BIC = bic_val
  )

  class(res) <- "summary.boostpp_model"
  return(res)
}

#' @export
print.summary.boostpp_model <- function(x, ...) {
  cat("==================================================\n")
  cat(sprintf(" BoostPP Model Evaluation (%s)\n", x$engine))
  cat("==================================================\n")
  cat(sprintf("Hyperparameters:\n"))
  cat(sprintf("  - Trees (Iterations) : %d\n", x$hyperparams$iterations))
  cat(sprintf("  - Max Depth          : %d\n", x$hyperparams$depth))
  cat(sprintf("  - Degrees of Freedom : %d\n", x$degrees_of_freedom))
  cat("--------------------------------------------------\n")
  cat(sprintf("Model Fit Metrics:\n"))
  cat(sprintf("  - Log-Likelihood     : %.4f\n", x$log_likelihood))
  cat(sprintf("  - Spatial BIC        : %.4f\n", x$BIC))
  cat("==================================================\n")
}
