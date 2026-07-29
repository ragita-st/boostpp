# ==============================================================================
# FILE: install_env.R
# DESKRIPSI: Fungsi pembantu untuk menginstal dependensi Python via Miniconda
# ==============================================================================

#' Install Python Dependencies for BoostPP
#'
#' Fungsi ini akan menginstal Miniconda (jika belum ada) dan membuat conda environment
#' terisolasi untuk menginstal dependensi (catboost, xgboost, numpy, pandas)
#' secara aman tanpa mengganggu sistem komputer pengguna.
#'
#' @param envname Karakter. Nama conda environment yang akan dibuat. Default: "boostpp_env"
#' @param restart_session Logika. Apakah R session perlu di-restart otomatis setelah instalasi?
#'
#' @export
install_boostpp <- function(envname = "boostpp_env", restart_session = TRUE) {

  message("Mempersiapkan lingkungan instalasi untuk BoostPP...")

  # 1. Pastikan Miniconda terinstal sebagai fondasi yang bersih
  tryCatch({
    miniconda_path <- reticulate::miniconda_path()
    if (!file.exists(miniconda_path)) {
      message("Miniconda tidak ditemukan di sistem.")
      message("Mengunduh dan menginstal Miniconda secara otomatis (proses ini butuh waktu beberapa menit)...")
      reticulate::install_miniconda()
    } else {
      message("Miniconda sudah tersedia.")
    }
  }, error = function(e) {
    message("Gagal memeriksa atau menginstal Miniconda. Pesan: ", e$message)
    stop("Instalasi dihentikan.")
  })

  # 2. Instalasi paket menggunakan conda environment
  packages <- c("catboost", "xgboost", "numpy", "pandas")

  tryCatch({
    message(sprintf("\nMembangun conda environment '%s' dan menginstal dependensi...", envname))

    # Gunakan conda_install untuk bypass masalah venv bawaan Windows
    reticulate::conda_install(
      envname = envname,
      packages = packages,
      pip = TRUE
    )

    message("\n=======================================================")
    message("Instalasi Berhasil! Lingkungan Python telah siap.")
    message(sprintf("Environment conda yang digunakan: %s", envname))
    message("=======================================================\n")

    if (restart_session && rstudioapi::isAvailable()) {
      message("Me-restart sesi R untuk menerapkan perubahan...")
      rstudioapi::restartSession()
    } else {
      message("Silakan restart sesi R Anda (Ctrl/Cmd + Shift + F10) sebelum memuat ulang package.")
    }

  }, error = function(e) {
    message("\n[ERROR] Instalasi gagal. Pesan error:")
    message(e$message)
  })
}
