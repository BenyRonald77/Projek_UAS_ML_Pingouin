import streamlit as st
import numpy as np
import pandas as pd
import pickle

# ================================
#     STREAMLIT PAGE CONFIG
# ================================

st.set_page_config(
    page_title="Melbourne Housing Prediction",
    page_icon="🏡",
    layout="centered"
)

st.markdown("""
    <h2 style='text-align:center; color:#4A90E2;'>
        🏡 Melbourne Housing Price Prediction
    </h2>
    <p style='text-align:center; color:gray; font-size:17px;'>
        Input manual fitur → Prediksi harga rumah di Melbourne (AUD & IDR)
    </p>
    <br>
""", unsafe_allow_html=True)

# ================================
#        LOAD MODEL PACKAGE
# ================================

try:
    with open("BestModel__RF_Pingouin.pkl", "rb") as f:
        package = pickle.load(f)
except FileNotFoundError:
    st.error("⛔ File BestModel__RF_Pingouin.pkl tidak ditemukan. Pastikan file berada di folder yang sama dengan app.py.")
    st.stop()
except Exception as e:
    st.error(f"⛔ Gagal memuat BestModel__RF_Pingouin.pkl: {e}")
    st.stop()

# model & error metrics from notebook
model = package["model"]
MODEL_MSE_TRAIN  = package["mse_train"]
MODEL_MSE_TEST   = package["mse_test"]
MODEL_MAE_TRAIN  = package["mae_train"]
MODEL_MAE_TEST   = package["mae_test"]
MODEL_RMSE_TRAIN = package["rmse_train"]
MODEL_RMSE_TEST  = package["rmse_test"]
MODEL_R2_TRAIN   = package["r2_train"]
MODEL_R2_TEST    = package["r2_test"]

# ================================
#  INPUT FITUR (VERTIKAL)
# ================================

st.header("📋 Input Fitur Rumah (Melbourne)")

# --- Fitur numerik ---
rooms = st.slider("Rooms (jumlah kamar)", 1, 10, 3)

distance = st.number_input(
    "Distance to CBD (km)",
    min_value=0.0,
    max_value=60.0,
    value=10.0,
    step=0.5
)

postcode = st.number_input(
    "Postcode",
    min_value=3000,
    max_value=4000,
    value=3000,
    step=1
)

propertycount = st.number_input(
    "Property count di area",
    min_value=0,
    max_value=30000,
    value=500,
    step=10
)

# --- Fitur kategorik ---
type_code = st.selectbox(
    "Type (tipe properti)",
    ["h - House", "u - Unit", "t - Townhouse"]
)
type_val = type_code.split(" ")[0]  # ambil 'h' / 'u' / 't'

method_code = st.selectbox(
    "Method (metode penjualan)",
    ["S - Sold", "SP - Sold Prior", "VB - Vendor Bid",
     "PI - Passed In", "PN - Private Sale"]
)
method_val = method_code.split(" ")[0]  # ambil 'S', 'SP', dst.

regionname = st.text_input(
    "Region name (misal: Southern Metropolitan)",
    "Southern Metropolitan"
)

# DataFrame 1 baris, kolom HARUS sama seperti saat training pipeline
input_dict = {
    "Rooms": rooms,
    "Distance": distance,
    "Postcode": postcode,
    "Propertycount": propertycount,
    "Type": type_val,
    "Regionname": regionname,
    "Method": method_val
}
input_df = pd.DataFrame([input_dict])

# ================================
#           PREDIKSI
# ================================
st.markdown("---")
st.subheader("🔮 Prediksi Harga")

predict_btn = st.button("🔍 Prediksi Sekarang", use_container_width=True)

if predict_btn:
    try:
        # model adalah Pipeline (preprocess + feature_selection + RandomForest)
        price_aud = model.predict(input_df)[0]

        # Konversi AUD → IDR 
        AUD_TO_IDR = 15000
        price_idr = price_aud * AUD_TO_IDR

        st.success("Prediksi berhasil!")
        st.markdown(f"""
            <h3 style='text-align:center; color:#4A90E2;'>
                Perkiraan Harga (AUD): <b>${price_aud:,.0f}</b><br>
                Perkiraan Harga (IDR): <b>Rp {price_idr:,.0f}</b>
            </h3>
        """, unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Terjadi error saat memprediksi: {e}")

# ================================
#     PENJELASAN PREDIKSI
# ================================

st.markdown("---")
st.subheader("📘 Penjelasan Prediksi")

st.markdown(f"""
**Interpretasi Berdasarkan Input:**

- **Rooms = {rooms}**  
  Semakin banyak kamar, umumnya harga rumah cenderung lebih tinggi.

- **Distance = {distance:.1f} km dari CBD**  
  Jarak ke pusat kota (CBD) memengaruhi harga; semakin dekat biasanya semakin mahal.

- **Postcode = {postcode}**  
  Mewakili area spesifik di Melbourne dengan karakteristik harga masing-masing.

- **Propertycount = {propertycount}**  
  Banyaknya properti di area dapat menggambarkan kepadatan dan perkembangan wilayah.

- **Type = {type_val.upper()}**  
  `h` = House, `u` = Unit, `t` = Townhouse. Tipe properti mempengaruhi nilai pasar.

- **Regionname = {regionname}**  
  Wilayah besar seperti *Southern Metropolitan*, *Western Metropolitan*, dll.

- **Method = {method_val}**  
  Kode metode penjualan: S, SP, VB, PI, atau PN.

---

### 📏 Akurasi Model (hasil dari training di notebook)

- **MSE Train:**  **{MODEL_MSE_TRAIN:,.2f}**  
- **MSE Test:**   **{MODEL_MSE_TEST:,.2f}**  

- **RMSE Train:** **{MODEL_RMSE_TRAIN:,.2f}**  
- **RMSE Test:**  **{MODEL_RMSE_TEST:,.2f}**  

- **MAE Train:**  ± **${MODEL_MAE_TRAIN:,.0f}**  
- **MAE Test:**   ± **${MODEL_MAE_TEST:,.0f}**  

- **R² Train:**   **{MODEL_R2_TRAIN:.2f}**  
- **R² Test:**    **{MODEL_R2_TEST:.2f}**

**Apa artinya?**

- MSE dan RMSE menggambarkan seberapa besar error kuadrat rata-rata;
  RMSE memiliki satuan yang sama dengan harga (AUD).  
- MAE menunjukkan rata-rata selisih absolut antara prediksi dan harga asli
  di data test: sekitar **${MODEL_MAE_TEST:,.0f}** AUD.  
- R² Test ≈ **{MODEL_R2_TEST*100:.0f}%** berarti model menjelaskan sekitar
  persentase tersebut dari variasi harga rumah di data test.  
- Prediksi adalah **estimasi**, bukan harga pasti — selalu ada margin error yang wajar.

---

**Catatan tentang model:**  
Model yang digunakan adalah **Random Forest Regressor** yang dibungkus dalam sebuah **Pipeline**
(meliputi imputasi missing value, penskalaan, encoding, dan seleksi fitur).  
Model ini mampu menangkap hubungan non-linear antara fitur numerik & kategorik
untuk memprediksi harga rumah di Melbourne secara fleksibel dan stabil.
""")
