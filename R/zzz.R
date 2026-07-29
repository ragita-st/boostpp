# ==============================================================================
# FILE: zzz.R
# DESKRIPSI: Fungsi inisialisasi lingkungan (Environment Setup) saat package dimuat
# ==============================================================================

cb <- NULL
xgb <- NULL
boostpp_py <- NULL

.onLoad <- function(libname, pkgname) {

  cb <<- reticulate::import("catboost", delay_load = TRUE)
  xgb <<- reticulate::import("xgboost", delay_load = TRUE)

  # 1. Cari path folder Python internal kita
  py_path <- system.file("python", package = pkgname)

  # Fallback krusial jika kita sedang testing menggunakan devtools::load_all()
  if (py_path == "") {
    py_path <- file.path(getwd(), "inst", "python")
  }

  # 2. Trik CRAN: Injeksi ke PYTHONPATH sebelum mesin Python menyala.
  # Mesin Python akan otomatis membaca variabel ini saat pertama kali hidup.
  curr_path <- Sys.getenv("PYTHONPATH")
  if (curr_path == "") {
    Sys.setenv(PYTHONPATH = py_path)
  } else {
    # Cegah duplikasi jika package di-load berkali-kali
    if (!grepl(py_path, curr_path, fixed = TRUE)) {
      Sys.setenv(PYTHONPATH = paste(py_path, curr_path, sep = .Platform$path.sep))
    }
  }

  # 3. Import dengan aman, karena Python sudah tahu letak file-nya
  boostpp_py <<- reticulate::import("catboostpp_objective", delay_load = TRUE)
}

.onAttach <- function(libname, pkgname) {
  packageStartupMessage("==================================================")
  packageStartupMessage(" BoostPP: Gradient Boosting for Point Processes")
  packageStartupMessage("==================================================")
  packageStartupMessage("Jika Anda baru pertama kali menggunakan package ini,")
  packageStartupMessage("jalankan perintah install_boostpp() untuk menyiapkan")
  packageStartupMessage("lingkungan Python.")
}
