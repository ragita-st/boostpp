# ==============================================================================
# FILE: prepare_data.R
# DESKRIPSI: Modul pra-pemrosesan mengubah point pattern (ppp) menjadi format
#            Berman-Turner tabular (boostpp_data) siap latih.
# ==============================================================================

#' Prepare Spatial Data for Gradient Boosting
#'
#' Fungsi ini mengekstrak objek spatial point pattern (ppp) beserta citra kovariatnya
#' menjadi skema kuadratur Berman-Turner. Menghasilkan design matrix, variabel respons,
#' dan bobot integrasi untuk CatBoost/XGBoost.
#'
#' @param points Objek spasial point pattern (`ppp` dari spatstat).
#' @param covariates List bernama (named list) yang berisi citra (`im`) spasial.
#' @param nd Resolusi grid untuk titik dummy (default: c(100, 100)).
#'
#' @return Objek S3 berkelas `boostpp_data`
#' @export
prepare_boostpp_data <- function(points, covariates = list(), nd = c(100, 100)) {

  # ----------------------------------------------------------------------------
  # 1. PLACEHOLDER UNTUK EKSPANSI MASA DEPAN (SCALABILITY)
  # ----------------------------------------------------------------------------

  # A. Pengecekan Linear Network (lpp dari spatstat.linnet)
  if (inherits(points, "lpp")) {
    # TODO: Implementasi ekstraksi titik dummy dan bobot 1D di sepanjang segmen garis
    stop("Fitur Linear Network Point Process belum tersedia pada versi MVP ini.")
  }

  # B. Pengecekan Multitype Point Process
  if (spatstat.geom::is.multitype(points)) {
    # TODO: Replikasi dummy points untuk setiap kategori/tipe (N_dummy x M_tipe)
    stop("Fitur Multitype Point Process belum tersedia pada versi MVP ini.")
  }

  # Validasi input untuk SPP standar
  if (!inherits(points, "ppp")) {
    stop("Input 'points' harus berupa objek 'ppp' dari package spatstat.")
  }

  # ----------------------------------------------------------------------------
  # 2. EKSTRAKSI SKEMA KUADRATUR (BERMAN-TURNER)
  # ----------------------------------------------------------------------------
  message("Membangun skema kuadratur Berman-Turner...")

  # Membuat skema kuadratur (menghasilkan sel Voronoi untuk event dan grid untuk dummy)
  Q <- spatstat.geom::quadscheme(points, nd = nd)

  # Ekstraksi komponen
  semua_titik <- spatstat.geom::union.quad(Q)
  bobot_w     <- spatstat.geom::w.quad(Q)
  is_event    <- spatstat.geom::is.data(Q) # TRUE jika event, FALSE jika dummy

  # ----------------------------------------------------------------------------
  # 3. PENYUSUNAN VARIABEL RESPONS (y_i)
  # ----------------------------------------------------------------------------
  # Rumus Poisson Berman-Turner: y_i = I_i / w_i
  # Di mana I_i = 1 untuk event, 0 untuk dummy
  y_respons <- ifelse(is_event, 1.0 / bobot_w, 0.0)

  # ----------------------------------------------------------------------------
  # 4. EKSTRAKSI KOVARIAT (FEATURE ENGINEERING)
  # ----------------------------------------------------------------------------
  n_titik <- spatstat.geom::npoints(semua_titik)
  X_fitur <- data.frame(Baris_ID = 1:n_titik)

  if (length(covariates) > 0) {
    message("Mengekstrak nilai kovariat pada titik kuadratur...")

    for (nama_kovariat in names(covariates)) {
      kov <- covariates[[nama_kovariat]]

      # Gunakan safelookup agar R tidak error jika titik tepat di garis batas
      nilai_ekstrak <- spatstat.geom::safelookup(kov, semua_titik)

      # Penanganan Missing Value (NA) - Imputasi Sederhana
      # Sering terjadi karena pembulatan numerik spasial di tepi jendela
      if (any(is.na(nilai_ekstrak))) {
        if (is.numeric(nilai_ekstrak)) {
          nilai_ekstrak[is.na(nilai_ekstrak)] <- mean(nilai_ekstrak, na.rm = TRUE)
        } else if (is.factor(nilai_ekstrak) || is.character(nilai_ekstrak)) {
          # Imputasi modus untuk data kategorikal
          modus_val <- names(sort(table(nilai_ekstrak), decreasing = TRUE))[1]
          nilai_ekstrak[is.na(nilai_ekstrak)] <- modus_val
        }
      }

      X_fitur[[nama_kovariat]] <- nilai_ekstrak
    }
  } else {
    # Jika model hanya berisi intercept (tanpa kovariat)
    X_fitur$DummyCov <- 1.0
  }

  X_fitur$Baris_ID <- NULL # Buang kolom bantuan

  # ----------------------------------------------------------------------------
  # 5. PEMBENTUKAN OBJEK S3 BERSKALA PACKAGE
  # ----------------------------------------------------------------------------

  # Hitung ekspektasi baseline spasial = log(N / Luas Area)
  luas_area <- spatstat.geom::area(spatstat.geom::Window(points))
  jumlah_event <- spatstat.geom::npoints(points)
  baseline_awal <- log(jumlah_event / luas_area)

  # Susun ke dalam list
  res <- list(
    X          = X_fitur,
    y          = y_respons,
    weight     = bobot_w,
    is_event   = is_event,
    metadata   = list(
      window       = spatstat.geom::Window(points),
      luas_area    = luas_area,
      n_event      = jumlah_event,
      n_quad       = n_titik,
      baseline_val = baseline_awal,
      coords       = list(x = semua_titik$x, y = semua_titik$y)
    )
  )

  # Set class attribute agar bisa berinteraksi elegan dengan fungsi S3 lainnya
  class(res) <- "boostpp_data"

  message(sprintf("Selesai! Terekstrak %d kejadian dan %d dummy points.",
                  jumlah_event, (n_titik - jumlah_event)))

  return(res)
}

#' Fungsi Helper: Print Object boostpp_data
#' Menjadikan output di konsol rapi, tidak membanjiri layar dengan angka
#' @export
print.boostpp_data <- function(x, ...) {
  cat("==================================================\n")
  cat(" BoostPP Data Object (Berman-Turner Quadrature)\n")
  cat("==================================================\n")
  cat(sprintf("Total Titik Kuadratur : %d\n", x$metadata$n_quad))
  cat(sprintf("  - Titik Kejadian    : %d\n", x$metadata$n_event))
  cat(sprintf("  - Titik Dummy       : %d\n", x$metadata$n_quad - x$metadata$n_event))
  cat(sprintf("Luas Area Jendela     : %.2f\n", x$metadata$luas_area))
  cat(sprintf("Baseline Log-Intensity: %.4f\n", x$metadata$baseline_val))
  cat("--------------------------------------------------\n")
  cat("Struktur Matriks Fitur (X):\n")
  str(x$X)
  cat("==================================================\n")
}
