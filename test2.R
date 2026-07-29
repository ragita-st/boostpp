# 1. Load library dan data bawaan spatstat
reticulate::use_condaenv("boostpp_env", required = TRUE)

library(spatstat)
data(bei)

# 2. Simulasikan pemuatan package kita
devtools::load_all()

# 3. Susun daftar kovariat
daftar_kovariat <- list(
  Elevasi = bei.extra$elev,
  Gradien = bei.extra$grad
)

# 4. Eksekusi fungsi pra-pemrosesan
data_siap <- prepare_boostpp_data(points = bei,
                                  covariates = daftar_kovariat,
                                  nd = c(100, 50))
print(data_siap)

######################################################
# 1. Simulasikan pemuatan ulang package (agar train_boostpp masuk memori)
devtools::load_all()

# 2. Latih model
# Kita gunakan iterations = 50 dan depth = 3 agar prosesnya sangat cepat untuk uji coba.
model_bei <- train_boostpp(
  data = data_siap,
  engine = "catboost",
  iterations = 50,
  depth = 3,
  verbose = TRUE # Set TRUE agar kita bisa melihat metrik NLL Poisson menurun tiap iterasi
)

print(model_bei)

##################################################
# 1. Simulasikan pemuatan ulang agar predict() dan summary() masuk
devtools::load_all()

# 2. UJI SUMMARY (MENGHITUNG BIC)
evaluasi_model <- summary(model_bei, data = data_siap)
print(evaluasi_model)

# 3. UJI PREDIKSI (MEMBANGUN PETA SPASIAL)
peta_intensitas <- predict(model_bei, covariates = daftar_kovariat, dimyx = c(50, 100))

# 4. VISUALISASIKAN HASILNYA!
plot(peta_intensitas, main = "Intensitas Spasial (CatBoostPP) - Data BEI")
points(bei, pch = 20, cex = 0.3, col = rgb(1,1,1, 0.4)) # Tumpuk titik aslinya sebagai putih transparan
