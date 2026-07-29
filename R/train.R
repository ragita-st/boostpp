# ==============================================================================
# FILE: train.R
# DESKRIPSI: Fungsi utama untuk melatih model CatBoost/XGBoost menggunakan
#            skema Berman-Turner dan custom Poisson Loss.
# ==============================================================================

#' Train Spatial Point Process Gradient Boosting Model
#'
#' @param data Objek `boostpp_data` hasil dari `prepare_boostpp_data()`.
#' @param engine Karakter. Pilihan engine: "catboost" (default) atau "xgboost".
#' @param iterations Integer. Jumlah pohon yang akan dibangun.
#' @param depth Integer. Kedalaman maksimum setiap pohon.
#' @param learning_rate Numerik. Laju pembelajaran (shrinkage).
#' @param l2_leaf_reg Numerik. Regularisasi L2 (hanya untuk CatBoost).
#' @param verbose Logika. Apakah ingin menampilkan log progres training?
#'
#' @return Objek S3 berkelas `boostpp_model`.
#' @export
train_boostpp <- function(data,
                          engine = "catboost",
                          iterations = 100L,
                          depth = 4L,
                          learning_rate = 0.01,
                          l2_leaf_reg = 10.0,
                          verbose = FALSE) {

  # 1. Validasi Input
  if (!inherits(data, "boostpp_data")) {
    stop("Input 'data' harus berupa objek 'boostpp_data' dari prepare_boostpp_data().")
  }

  engine <- tolower(engine)
  if (!(engine %in% c("catboost", "xgboost"))) {
    stop("Engine tidak didukung. Pilih 'catboost' atau 'xgboost'.")
  }

  message(sprintf("Memulai proses training menggunakan %s...", toupper(engine)))
  waktu_mulai <- Sys.time()

  # 2. Persiapan Data ke Format Python
  X_py <- reticulate::r_to_py(data$X)
  y_py <- reticulate::r_to_py(data$y)
  w_py <- reticulate::r_to_py(data$weight)

  # Baseline Spasial (log(N / Area))
  base_val <- data$metadata$baseline_val
  n_rows <- nrow(data$X)
  baseline_py <- reticulate::r_to_py(rep(base_val, n_rows))

  model_terlatih <- NULL

  # 3. Eksekusi Engine Spesifik
  if (engine == "catboost") {

    # Deteksi fitur kategorikal otomatis untuk CatBoost
    cat_features <- which(sapply(data$X, is.factor) | sapply(data$X, is.character)) - 1L
    if (length(cat_features) == 0) cat_features <- NULL else cat_features <- as.list(cat_features)

    # Buat Pool CatBoost
    cb_pool <- cb$Pool(
      data = X_py,
      label = y_py,
      weight = w_py,
      baseline = baseline_py,
      cat_features = cat_features
    )

    # Inisialisasi Model
    model_terlatih <- cb$CatBoostRegressor(
      loss_function = boostpp_py$SpatialPoissonObjective(),
      eval_metric = boostpp_py$SpatialPoissonMetric(),
      iterations = as.integer(iterations),
      depth = as.integer(depth),
      learning_rate = learning_rate,
      l2_leaf_reg = l2_leaf_reg,
      bootstrap_type = "No",
      leaf_estimation_method = "Newton",
      leaf_estimation_iterations = 1L,
      verbose = verbose
    )

    # Latih Model
    model_terlatih$fit(cb_pool)

  } else if (engine == "xgboost") {

    stop("XGBoost backend masih dalam tahap integrasi pada versi MVP ini.")
    # TODO: Implementasi xgboost backend menggunakan xgboostpp_objective.py

  }

  waktu_selesai <- Sys.time()
  durasi <- round(as.numeric(difftime(waktu_selesai, waktu_mulai, units = "secs")), 2)
  message(sprintf("Training selesai dalam %s detik.", durasi))

  # 4. Pembentukan Objek Model S3
  res <- list(
    model = model_terlatih,
    engine = engine,
    params = list(
      iterations = iterations,
      depth = depth,
      learning_rate = learning_rate
    ),
    data_metadata = data$metadata, # Bawa metadata spasial untuk keperluan prediksi nanti
    training_time = durasi
  )

  class(res) <- "boostpp_model"
  return(res)
}

#' @export
print.boostpp_model <- function(x, ...) {
  cat("==================================================\n")
  cat(sprintf(" BoostPP Model (%s)\n", toupper(x$engine)))
  cat("==================================================\n")
  cat(sprintf("Trees (Iterations) : %d\n", x$params$iterations))
  cat(sprintf("Max Depth          : %d\n", x$params$depth))
  cat(sprintf("Learning Rate      : %f\n", x$params$learning_rate))
  cat("--------------------------------------------------\n")
  cat(sprintf("Spasial Domain     : %d titik kejadian\n", x$data_metadata$n_event))
  cat(sprintf("Training Time      : %s detik\n", x$training_time))
  cat("==================================================\n")
}
