# ==============================================================================
# FILE: predict.R
# DESKRIPSI: S3 method untuk memprediksi intensitas spasial dan merakitnya
#            kembali menjadi objek citra (im) spatstat.
# ==============================================================================

#' Predict Spatial Intensity Surface
#'
#' Menghasilkan peta intensitas spasial (lambda) dari model BoostPP yang terlatih.
#'
#' @param object Objek model berkelas `boostpp_model`.
#' @param covariates List bernama berisi objek `im` (covariates) untuk area prediksi.
#' @param dimyx Resolusi piksel grid prediksi (default: c(100, 100)).
#' @param ... Argumen tambahan (tidak digunakan saat ini).
#'
#' @return Objek citra spasial (`im` dari spatstat) yang berisi nilai intensitas.
#' @export
predict.boostpp_model <- function(object, covariates = list(), dimyx = c(100, 100), ...) {

  message("Membangun grid prediksi spasial...")
  win <- object$data_metadata$window

  # 1. Buat Mask (Kisi Raster) dan ubah ke data.frame yang aman
  mask <- spatstat.geom::as.mask(win, dimyx = dimyx)
  df_mask <- as.data.frame(mask) # Kolom: x, y, value (TRUE/FALSE)

  # Filter hanya piksel yang berada di dalam jendela pengamatan (value == TRUE)
  df_inside <- df_mask[df_mask$value == TRUE, ]

  pts_inside <- list(x = df_inside$x, y = df_inside$y)
  n_pts <- length(pts_inside$x)

  if (n_pts == 0) {
    stop("Gagal membangun grid: jumlah titik piksel di dalam window bernilai 0.")
  }

  # 2. Ekstraksi Nilai Kovariat pada Grid Prediksi
  message(sprintf("Mengekstrak kovariat pada %d piksel...", n_pts))
  X_new <- data.frame(Baris_ID = 1:n_pts)

  if (length(covariates) > 0) {
    for (nama_kovariat in names(covariates)) {
      kov <- covariates[[nama_kovariat]]
      nilai_ekstrak <- spatstat.geom::safelookup(kov, pts_inside)

      # Imputasi NA jika ada yang meleset di tepi raster
      if (any(is.na(nilai_ekstrak))) {
        if (is.numeric(nilai_ekstrak)) {
          nilai_ekstrak[is.na(nilai_ekstrak)] <- mean(nilai_ekstrak, na.rm = TRUE)
        } else {
          modus_val <- names(sort(table(nilai_ekstrak), decreasing = TRUE))[1]
          nilai_ekstrak[is.na(nilai_ekstrak)] <- modus_val
        }
      }
      X_new[[nama_kovariat]] <- nilai_ekstrak
    }
  } else {
    X_new$DummyCov <- 1.0
  }
  X_new$Baris_ID <- NULL

  # 3. Inferensi ke Backend Python (CatBoost)
  message("Melakukan inferensi model...")
  X_py <- reticulate::r_to_py(X_new)

  F_delta_py <- object$model$predict(X_py)
  F_delta    <- as.numeric(reticulate::py_to_r(F_delta_py))

  # 4. Rekonstruksi Matematika Spasial (Delta + Baseline)
  F_total    <- object$data_metadata$baseline_val + F_delta
  lambda_hat <- exp(F_total)

  # 5. Rakit Kembali Menjadi Objek Citra Spasial (im)
  Z_matrix <- matrix(NA_real_, nrow = mask$dim[1], ncol = mask$dim[2])

  # Petakan kembali nilai prediksi ke matriks citra berdasarkan indeks baris asli mask
  # as.data.frame(mask) menyusun baris secara berurutan matriks grid
  idx_valid <- which(df_mask$value == TRUE)
  Z_matrix[idx_valid] <- lambda_hat

  lambda_im <- spatstat.geom::im(Z_matrix,
                                 xcol = mask$xcol,
                                 yrow = mask$yrow)

  message("Prediksi spasial selesai.")
  return(lambda_im)
}
