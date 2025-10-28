# Dashboard Prediksi Emisi Karbon Global

**Kelompok 5 SDGs 13 – Climate Action**  
_Aplikasi Analisis dan Prediksi Emisi CO₂ Menggunakan Streamlit_

## Deskripsi Proyek

Proyek ini bertujuan untuk menganalisis dan memprediksi **emisi karbon dioksida (CO₂)** secara global berdasarkan indikator ekonomi dan energi terbarukan.  
Dashboard ini dikembangkan menggunakan **Python dan Streamlit**, dengan pendekatan data-driven untuk mendukung tujuan **SDGs 13: Climate Action**.

Aplikasi ini memungkinkan pengguna untuk:

- Melihat **tren dan korelasi** antara GDP, populasi, dan emisi CO₂.
- Menganalisis **pengaruh energi terbarukan** terhadap penurunan emisi karbon.
- Melakukan **prediksi emisi CO₂** menggunakan model machine learning (Random Forest & XGBoost).
- Mengeksplorasi dataset dari berbagai sumber internasional seperti **World Bank**, **Our World in Data**, dan **Kaggle**.

## Struktur Folder

TUBES/
│
├── dashboard/
│ ├── APP1.py ← File utama Streamlit
│ ├── venv/ ← Virtual environment
│
├── data/
│ ├── 01 renewable-share-energy.csv
│ ├── 02 modern-renewable-energy-consumption.csv
│ ├── 03 modern-renewable-prod.csv
│ ├── 04 share-electricity-renewables.csv
│ ├── CO₂ Emissions by Country.csv
│ ├── Countries GDP 1960-2020.csv
│ ├── World Population 1960–2020.csv
│ ├── CO2 Emission by Country (Kaggle).csv
│ ├── Global Energy Consumption (Kaggle).csv
│ ├── Renewable Energy Production (Kaggle).csv
│ └── Electricity Generation Sources (Kaggle).csv
│
├── img/ ← Folder untuk gambar hasil visualisasi
├── notebook.ipynb ← File eksplorasi awal di Jupyter Notebook
├── requirements.txt ← Daftar library yang dibutuhkan
└── README.md ← Dokumentasi proyek

## Cara Menjalankan Proyek

### 1️ Clone atau Download Repository

git clone https://github.com/username/tubes-emisi-co2.git
cd tubes/dashboard

### 2️ Buat dan Aktifkan Virtual Environment

python -m venv venv
.\venv\Scripts\Activate

### 3️ Install Dependensi

pip install -r ../requirements.txt

### 4️ Jalankan Aplikasi Streamlit

streamlit run APP1.py

Aplikasi akan otomatis terbuka di browser di alamat:
http://localhost:8501

## Fitur Utama Dashboard

| Fitur                | Deskripsi                                                             |
| -------------------- | --------------------------------------------------------------------- |
| Home                 | Informasi umum, hipotesis, dan ringkasan dataset                      |
| Ringkasan Dataset    | Menampilkan informasi dari setiap dataset                             |
| Visualisasi EDA      | Korelasi GDP, populasi, dan energi terhadap emisi CO₂                 |
| Visualisasi Lanjutan | Analisis pengaruh energi & listrik terbarukan terhadap emisi          |
| Prediksi Emisi CO₂   | Model machine learning (Random Forest & XGBoost) untuk estimasi emisi |

## Model Machine Learning

Aplikasi menggunakan dua model utama untuk prediksi:

- Random Forest Regressor
- XGBoost Regressor

Metrik evaluasi yang digunakan:

- R² Score
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)

## Sumber Dataset

### Sumber Internasional

- Our World in Data : CO₂ Emissions(https://ourworldindata.org/co2-emissions)
- World Bank : GDP and Population(https://data.worldbank.org/)
- Our World in Data : Renewable Energy(https://ourworldindata.org/renewable-energy)

### Sumber Kaggle

- CO₂ Emissions by Country Dataset : Kaggle(https://www.kaggle.com/datasets/ankanhore545/carbon-dioxide-emission-by-country)
- Global Energy Consumption Dataset : Kaggle(https://www.kaggle.com/datasets/pralabhpoudel/global-energy-consumption)
- Renewable Energy Production Dataset : Kaggle(https://www.kaggle.com/datasets/anshtanwar/global-renewable-energy-production)
- Electricity Generation by Source Dataset : Kaggle(https://www.kaggle.com/datasets/akhilvishnuk/electricity-generation-by-source)

## Tim Pengembang

Kelompok 5 – SDGs 13 (Climate Action)

1. Juliyana Herman
2. Jeny Fajarwati
3. Rabiatul Adawia
