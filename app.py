
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# =====================================
# 1. KONFIGURASI APLIKASI
# =====================================

st.set_page_config(
    page_title="Prediksi Jenis Tayangan Netflix",
    page_icon="🎬",
    layout="centered"
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model_netflix_pipeline.pkl"
EVALUASI_PATH = BASE_DIR / "evaluasi_model.pkl"


# =====================================
# 2. CACHING MODEL DAN EVALUASI
# =====================================

@st.cache_resource
def muat_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def muat_evaluasi():
    return joblib.load(EVALUASI_PATH)


try:
    model = muat_model()

except FileNotFoundError:
    st.error("File model_netflix_pipeline.pkl tidak ditemukan.")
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
        help="Contoh: September 24, 2021"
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

        tanggal = pd.to_datetime(
            date_added.strip(),
            errors="coerce"
        )

        if pd.isna(tanggal):
            st.error(
                "Format tanggal tidak valid. "
                "Gunakan contoh: September 24, 2021."
            )

        else:

            tanggal_format = tanggal.strftime("%B %d, %Y")

            data_baru = pd.DataFrame([{
                "country": country.strip(),
                "release_year": int(release_year),
                "rating": rating,
                "listed_in": listed_in.strip(),
                "date_added": tanggal_format
            }])

            # =====================================
            # 6. PROSES PREDIKSI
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

                # Visualisasi probabilitas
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
                    f"Terjadi kesalahan saat prediksi: {e}"
                )


# =====================================
# 7. EVALUASI MODEL
# =====================================

st.divider()
st.header("Evaluasi Model")

try:

    evaluasi = muat_evaluasi()

    st.write(
        "Evaluasi dilakukan menggunakan data pengujian "
        "untuk mengukur kinerja Random Forest Classifier."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Accuracy",
            f"{evaluasi['accuracy']:.2%}"
        )

        st.metric(
            "Precision",
            f"{evaluasi['precision']:.2%}"
        )

    with col2:
        st.metric(
            "Recall",
            f"{evaluasi['recall']:.2%}"
        )

        st.metric(
            "F1-Score",
            f"{evaluasi['f1_score']:.2%}"
        )

    # Confusion Matrix
    st.subheader("Confusion Matrix")

    cm = evaluasi["confusion_matrix"]
    kelas = evaluasi["classes"]

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.imshow(cm, cmap="Blues")

    ax.set_title("Confusion Matrix Random Forest")
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")

    ax.set_xticks(range(len(kelas)))
    ax.set_yticks(range(len(kelas)))

    ax.set_xticklabels(kelas)
    ax.set_yticklabels(kelas)

    for i in range(len(kelas)):
        for j in range(len(kelas)):
            ax.text(
                j, i, cm[i][j],
                ha="center",
                va="center",
                color="black"
            )

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

except FileNotFoundError:
    st.warning(
        "File evaluasi_model.pkl belum tersedia. "
        "Silakan unggah file hasil evaluasi dari Google Colab."
    )

except Exception as e:
    st.error(f"Evaluasi model gagal ditampilkan: {e}")


# =====================================
# 8. INFORMASI MODEL
# =====================================

st.divider()
st.header("Informasi Model")

st.write("**Algoritma:** Random Forest Classifier")
st.write("**Dataset:** Netflix Titles")
st.write("**Jumlah data awal:** 8.807")
st.write("**Jumlah fitur:** 5 atribut")
st.write("**Target:** Movie dan TV Show")
st.write("**Preprocessing:** SimpleImputer dan OneHotEncoder")
st.write("**Caching:** st.cache_resource dan st.cache_data")
st.write("**Evaluasi:** Accuracy, Precision, Recall, F1-Score")
