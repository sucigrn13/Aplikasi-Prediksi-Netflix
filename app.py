
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# =====================================
# 1. KONFIGURASI APLIKASI
# =====================================

st.set_page_config(
    page_title="Prediksi Jenis Tayangan Netflix",
    page_icon="🎬",
    layout="centered"
)

MODEL_PATH = Path(__file__).parent / "model_netflix_pipeline.pkl"


# =====================================
# 2. CACHING MODEL
# =====================================

@st.cache_resource
def muat_model():
    """Memuat model sekali dan menyimpannya dalam cache."""
    return joblib.load(MODEL_PATH)


try:
    model = muat_model()

except FileNotFoundError:
    st.error(
        "File model tidak ditemukan. "
        "Pastikan model_netflix_pipeline.pkl berada "
        "dalam folder yang sama dengan app.py."
    )
    st.stop()

except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()


# =====================================
# 3. TAMPILAN APLIKASI
# =====================================

st.title("🎬 Prediksi Jenis Tayangan Netflix")

st.write(
    "Aplikasi ini digunakan untuk memprediksi jenis tayangan "
    "Netflix menggunakan algoritma Random Forest Classifier."
)

st.divider()

st.subheader("Masukkan Data Tayangan")


# =====================================
# 4. INPUT DATA
# =====================================

with st.form("form_prediksi"):

    country = st.text_input(
        "Country",
        value="United States"
    )

    release_year = st.number_input(
        "Release Year",
        min_value=1925,
        max_value=2021,
        value=2020,
        step=1
    )

    rating = st.selectbox(
        "Rating",
        [
            "TV-MA", "TV-14", "TV-PG", "R",
            "PG-13", "TV-Y7", "TV-Y", "PG",
            "TV-G", "NR", "G", "TV-Y7-FV",
            "NC-17", "UR"
        ]
    )

    listed_in = st.text_input(
        "Listed In",
        value="Dramas, International Movies"
    )

    date_added = st.text_input(
        "Date Added",
        value="September 24, 2021",
        help="Contoh format: September 24, 2021"
    )

    tombol_prediksi = st.form_submit_button(
        "Prediksi Jenis Tayangan",
        use_container_width=True
    )


# =====================================
# 5. VALIDASI INPUT
# =====================================

if tombol_prediksi:

    if not country.strip():
        st.error("Country tidak boleh kosong.")

    elif not listed_in.strip():
        st.error("Listed In tidak boleh kosong.")

    elif not date_added.strip():
        st.error("Date Added tidak boleh kosong.")

    else:

        # Memeriksa format tanggal
        tanggal = pd.to_datetime(
            date_added.strip(),
            errors="coerce"
        )

        if pd.isna(tanggal):
            st.error(
                "Format Date Added tidak valid. "
                "Gunakan contoh: September 24, 2021."
            )

        else:

            # Menyesuaikan format tanggal dengan dataset
            tanggal_format = tanggal.strftime("%B %d, %Y")

            # =====================================
            # 6. MENYIAPKAN DATA PREDIKSI
            # =====================================

            data_baru = pd.DataFrame([{
                "country": country.strip(),
                "release_year": int(release_year),
                "rating": rating,
                "listed_in": listed_in.strip(),
                "date_added": tanggal_format
            }])

            # =====================================
            # 7. PROSES PREDIKSI DAN ERROR HANDLING
            # =====================================

            try:

                hasil = model.predict(data_baru)[0]

                st.success("Prediksi berhasil dilakukan!")

                st.subheader("Hasil Prediksi")

                if hasil == "Movie":
                    st.success("Jenis Tayangan: MOVIE 🎬")

                elif hasil == "TV Show":
                    st.success("Jenis Tayangan: TV SHOW 📺")

                else:
                    st.info(f"Jenis Tayangan: {hasil}")

                # Menampilkan probabilitas jika tersedia
                if hasattr(model, "predict_proba"):

                    probabilitas = model.predict_proba(
                        data_baru
                    )[0]

                    kelas = model.classes_

                    grafik = pd.DataFrame({
                        "Jenis Tayangan": kelas,
                        "Probabilitas": probabilitas
                    })

                    grafik = grafik.set_index(
                        "Jenis Tayangan"
                    )

                    st.write("**Probabilitas Prediksi:**")
                    st.bar_chart(grafik)

            except Exception as e:

                st.error(
                    f"Terjadi kesalahan saat melakukan prediksi: {e}"
                )


# =====================================
# 8. INFORMASI MODEL
# =====================================

st.divider()

st.subheader("Informasi Model")

st.write("**Algoritma:** Random Forest Classifier")
st.write("**Dataset:** Netflix Titles")
st.write("**Jumlah fitur:** 5 atribut")
st.write("**Target:** Movie dan TV Show")
st.write("**Preprocessing:** SimpleImputer dan OneHotEncoder")
st.write("**Caching:** st.cache_resource")
