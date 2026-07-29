# ==============================================================================
# VERIFIKASI BACKEND PYTHON DAN ENVIRONMENT
# ==============================================================================

# 1. Pastikan devtools terinstal
reticulate::use_condaenv("boostpp_env", required = TRUE)

if (!requireNamespace("devtools", quietly = TRUE)) {
  install.packages("devtools")
}

# 2. Simulasi Load Package
# Fungsi ini akan membaca folder R/, mengeksekusi install_env.R dan zzz.R,
# serta memicu fungsi .onLoad() secara otomatis.
devtools::load_all()

# 3. Uji Fungsi Instalasi Environment (Jalankan HANYA 1 KALI)
# install_boostpp(envname = "boostpp_env", restart_session = FALSE)

# 4. Verifikasi Modul Python
# 'boostpp_py' adalah objek global yang kita definisikan di zzz.R
if (is.null(boostpp_py)) {
  stop("GAGAL: Modul Python tidak termuat. Periksa zzz.R dan lokasi inst/python/")
} else {
  cat("SUKSES: Skrip Python berhasil di-load via reticulate!\n")
}

# 3. Uji Matematis Kelas CatBoost
objektif <- boostpp_py$SpatialPoissonObjective()
hasil_kalkulasi <- objektif$calc_ders_range(
  approxes = list(0.0),
  targets = list(1.0),
  weights = list(2.0)
)

gradien <- hasil_kalkulasi[[1]][[1]]
hessian <- hasil_kalkulasi[[1]][[2]]

cat(sprintf("Input  -> Prediksi F: 0 | Target y: 1 | Bobot w: 2\n"))
cat(sprintf("Output -> Gradien: %f | Hessian: %f\n", gradien, hessian))
