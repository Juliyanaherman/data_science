import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Konfigurasi halaman
st.set_page_config(
    page_title="Dashboard Prediksi Emisi CO₂ Global",
    page_icon="🌍",
    layout="wide"
)

# Judul utama
st.title("🌍 Dashboard Prediksi Emisi Karbon Global")
st.markdown("### Kelompok 5 SDGs 13 - Analisis Menggunakan XGBoost dan Random Forest")
st.markdown("**Anggota:** Juliyana Herman, Jeny Fajarwati, Rabiatul Adawia")

# Sidebar untuk navigasi
st.sidebar.title("📊 Navigasi")
menu = st.sidebar.radio(
    "Pilih Halaman:",
    ["🏠 Home", "📋 Ringkasan Dataset", "📈 Visualisasi EDA", "📊 Visualisasi Data Lanjutan", "🔮 Prediksi"]
)

# Fungsi untuk memuat dan memproses data asli
@st.cache_data
def load_and_process_data():
    try:
        # ===== LOAD SEMUA DATASET =====
        st.info("📂 Memuat dataset...")
        
        # 1. Renewable Share Energy
        df_renewable_share = pd.read_csv("../data/01 renewable-share-energy.csv")
        df_renewable_share.rename(columns={
            'Entity': 'Entity',
            'Code': 'Code',
            'Year': 'Year',
            'Renewables (% equivalent primary energy)': 'Renewable_Share_Energy'
        }, inplace=True)
        df_renewable_share.dropna(subset=['Code'], inplace=True)
        
        # 2. Modern Renewable Consumption
        df_modern_consumption = pd.read_csv("../data/02 modern-renewable-energy-consumption.csv")
        # Hitung total konsumsi
        consumption_cols = [col for col in df_modern_consumption.columns if 'TWh' in col]
        if consumption_cols:
            df_modern_consumption[consumption_cols] = df_modern_consumption[consumption_cols].fillna(0)
            df_modern_consumption['Total_Renewable_TWh'] = df_modern_consumption[consumption_cols].sum(axis=1)
        df_modern_consumption.dropna(subset=['Code'], inplace=True)
        
        # 3. Modern Renewable Production
        df_modern_prod = pd.read_csv("../data/03 modern-renewable-prod.csv")
        df_modern_prod.dropna(subset=['Code'], inplace=True)
        
        # 4. Share Electricity Renewables
        df_share_electricity = pd.read_csv("../data/04 share-electricity-renewables.csv")
        df_share_electricity.rename(columns={
            'Renewables (% electricity)': 'Share_Electricity_Renewables'
        }, inplace=True)
        df_share_electricity.dropna(subset=['Code'], inplace=True)
        
        # 5. CO2 Emissions
        df_co2 = pd.read_csv("../data/CO₂ Emissions by Country.csv")
        df_co2.rename(columns={
            'country_name': 'Entity',
            'country_code': 'Code',
            'year': 'Year',
            'value': 'CO2_Emissions_kt'
        }, inplace=True)
        df_co2.dropna(subset=['Code'], inplace=True)
        
        # 6. GDP (Wide to Long format)
        df_gdp = pd.read_csv("../data/Countries GDP 1960-2020.csv")
        id_vars_gdp = ['Country Name', 'Country Code']
        df_gdp_long = df_gdp.melt(
            id_vars=id_vars_gdp,
            var_name='Year',
            value_name='GDP'
        )
        df_gdp_long['Year'] = df_gdp_long['Year'].astype(int)
        df_gdp_long.rename(columns={
            'Country Name': 'Entity',
            'Country Code': 'Code'
        }, inplace=True)
        df_gdp_long.dropna(subset=['GDP'], inplace=True)
        
        # 7. Population (Wide to Long format)
        df_population = pd.read_csv("../data/World Population 1960–2020.csv")
        df_population_clean = df_population.drop(columns=['Indicator Name', 'Indicator Code'], errors='ignore')
        df_population_long = df_population_clean.melt(
            id_vars=['Country Name', 'Country Code'],
            var_name='Year',
            value_name='Population'
        )
        df_population_long['Year'] = df_population_long['Year'].astype(int)
        df_population_long.rename(columns={
            'Country Name': 'Entity',
            'Country Code': 'Code'
        }, inplace=True)
        df_population_long.dropna(subset=['Population'], inplace=True)
        
        # ===== MERGE SEMUA DATASET =====
        st.info("🔄 Menggabungkan dataset...")
        
        join_keys = ['Code', 'Year']
        
        # Mulai dengan GDP dan Population
        df_all = pd.merge(
            df_gdp_long[['Code', 'Year', 'Entity', 'GDP']],
            df_population_long[['Code', 'Year', 'Population']],
            on=join_keys,
            how='outer'
        )
        
        # Merge dengan CO2
        df_all = pd.merge(
            df_all,
            df_co2[['Code', 'Year', 'CO2_Emissions_kt']],
            on=join_keys,
            how='outer'
        )
        
        # Merge dengan Renewable Share
        df_all = pd.merge(
            df_all,
            df_renewable_share[['Code', 'Year', 'Renewable_Share_Energy']],
            on=join_keys,
            how='outer'
        )
        
        # Merge dengan Share Electricity
        df_all = pd.merge(
            df_all,
            df_share_electricity[['Code', 'Year', 'Share_Electricity_Renewables']],
            on=join_keys,
            how='outer'
        )
        
        # Merge dengan Modern Consumption (jika ada Total_Renewable_TWh)
        if 'Total_Renewable_TWh' in df_modern_consumption.columns:
            df_all = pd.merge(
                df_all,
                df_modern_consumption[['Code', 'Year', 'Total_Renewable_TWh']],
                on=join_keys,
                how='outer'
            )
        else:
            df_all['Total_Renewable_TWh'] = 0
        
        # Clean final dataframe
        df_all = df_all.replace([np.inf, -np.inf], np.nan)
        
        st.success(f"✅ Data berhasil dimuat! Total {len(df_all):,} baris")
        
        # Return semua dataframe untuk ringkasan
        return {
            'merged': df_all,
            'renewable_share': df_renewable_share,
            'modern_consumption': df_modern_consumption,
            'modern_prod': df_modern_prod,
            'share_electricity': df_share_electricity,
            'co2': df_co2,
            'gdp': df_gdp_long,
            'population': df_population_long}
        
    except FileNotFoundError as e:
        st.error(f"❌ File tidak ditemukan: {e}")
        st.warning("Pastikan semua file CSV ada di folder yang sama dengan script Streamlit ini.")
        return None
    except Exception as e:
        st.error(f"❌ Error saat memuat data: {e}")
        return None

# Load data
data_dict = load_and_process_data()

# Jika data tidak berhasil dimuat, hentikan aplikasi
if data_dict is None:
    st.stop()

df_all = data_dict['merged']

# ===== HALAMAN HOME =====
if menu == "🏠 Home":
    st.header("Selamat Datang di Dashboard Analisis Emisi CO₂")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Data", f"{len(df_all):,}")
    with col2:
        st.metric("Rentang Tahun", "1960-2020")
    with col3:
        st.metric("Jumlah Negara", len(df_all['Entity'].unique()))
    
    st.markdown("---")
    
    st.subheader("📋 Pertanyaan Penelitian")
    st.markdown("""
    1. Apakah ada hubungan antara PDB dan emisi CO₂ per negara?
    2. Bagaimana populasi mempengaruhi tingkat emisi CO₂?
    3. Apakah peningkatan konsumsi dan produksi energi terbarukan dapat menurunkan emisi CO₂?
    4. Seberapa besar kontribusi energi listrik dari sumber terbarukan terhadap pengurangan emisi?
    5. Faktor apa yang paling berpengaruh dalam memprediksi emisi CO₂ secara global?
    """)
    
    st.subheader("🔬 Hipotesis")
    st.markdown("""
    - **H1:** Semakin tinggi PDB suatu negara, semakin besar emisi CO₂-nya
    - **H2:** Populasi yang besar cenderung meningkatkan emisi CO₂
    - **H3:** Konsumsi energi terbarukan berpengaruh negatif terhadap emisi CO₂
    - **H4:** Produksi energi terbarukan berperan penting dalam mengurangi emisi CO₂
    - **H5:** Model XGBoost akan menghasilkan akurasi prediksi lebih tinggi
    """)
    
    st.markdown("---")
    
    st.subheader("📊 Ringkasan Dataset")
    
    # Informasi Dataset
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📁 Sumber Data")
        st.markdown("""
        1. **Renewable Share Energy** - Persentase energi terbarukan
        2. **Modern Renewable Consumption** - Konsumsi energi terbarukan (TWh)
        3. **Modern Renewable Production** - Produksi energi terbarukan
        4. **Share Electricity Renewables** - Persentase listrik dari energi terbarukan
        5. **CO₂ Emissions** - Emisi karbon dioksida (kiloton)
        6. **GDP** - Produk Domestik Bruto (US$)
        7. **Population** - Jumlah penduduk per negara
        """)
        
    with col2:
        st.markdown("#### 📈 Statistik Dataset")
        st.write(f"**Total Baris:** {len(df_all):,}")
        st.write(f"**Total Kolom:** {len(df_all.columns)}")
        st.write(f"**Jumlah Negara:** {df_all['Entity'].nunique()}")
        st.write(f"**Rentang Tahun:** {int(df_all['Year'].min())} - {int(df_all['Year'].max())}")
        st.write(f"**Missing Values:** {df_all.isnull().sum().sum():,}")
    
    # Preview Data
    st.markdown("#### 🔍 Preview Data")
    st.dataframe(df_all.head(10), use_container_width=True)
    
    # Statistik Deskriptif
    st.markdown("#### 📊 Statistik Deskriptif")
    numeric_cols = df_all.select_dtypes(include=[np.number]).columns.tolist()
    st.dataframe(df_all[numeric_cols].describe(), use_container_width=True)

# ===== HALAMAN RINGKASAN DATASET =====
elif menu == "📋 Ringkasan Dataset":
    st.header("📋 Ringkasan Dataset")
    
    # Pilihan dataset
    dataset_option = st.selectbox(
        "Pilih Dataset:",
        [
            "Dataset Gabungan (Merged)",
            "1. Renewable Share Energy",
            "2. Modern Renewable Consumption",
            "3. Modern Renewable Production",
            "4. Share Electricity Renewables",
            "5. CO₂ Emissions",
            "6. GDP (Produk Domestik Bruto)",
            "7. Population (Populasi)"
        ]
    )
    
    st.markdown("---")
    
    # Dataset Gabungan
    if dataset_option == "Dataset Gabungan (Merged)":
        st.subheader("🌍 Dataset Gabungan (Merged)")
        st.markdown("""
        **Deskripsi:** Dataset hasil penggabungan dari 7 dataset berbeda yang berisi informasi lengkap 
        tentang emisi CO₂, GDP, populasi, dan energi terbarukan per negara dari tahun 1960-2020.
        """)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Baris", f"{len(df_all):,}")
        with col2:
            st.metric("Total Kolom", len(df_all.columns))
        with col3:
            st.metric("Jumlah Negara", df_all['Entity'].nunique())
        
        st.markdown("#### 📊 Informasi Kolom")
        st.dataframe(pd.DataFrame({
            'Kolom': df_all.columns,
            'Tipe Data': df_all.dtypes.values,
            'Missing Values': df_all.isnull().sum().values,
            'Missing %': (df_all.isnull().sum().values / len(df_all) * 100).round(2)
        }), use_container_width=True)
        
        st.markdown("#### 🔍 Preview Data (10 Baris Pertama)")
        st.dataframe(df_all.head(10), use_container_width=True)
        
        st.markdown("#### 📈 Statistik Deskriptif")
        st.dataframe(df_all.describe(), use_container_width=True)
    
    # Dataset 1: Renewable Share Energy
    elif dataset_option == "1. Renewable Share Energy":
        df = data_dict['renewable_share']
        st.subheader("🌱 Renewable Share Energy")
        st.markdown("""
        **Deskripsi:** Dataset ini berisi persentase energi terbarukan terhadap total konsumsi energi primer per negara.
        
        **Variabel Utama:**
        - `Renewable_Share_Energy`: Persentase energi terbarukan (%)
        """)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Baris", f"{len(df):,}")
        with col2:
            st.metric("Rentang Tahun", f"{int(df['Year'].min())} - {int(df['Year'].max())}")
        with col3:
            st.metric("Jumlah Negara", df['Entity'].nunique())
        
        st.markdown("#### 🔍 Preview Data")
        st.dataframe(df.head(10), use_container_width=True)
        
        st.markdown("#### 📈 Statistik Deskriptif")
        st.dataframe(df.describe(), use_container_width=True)
    
    # Dataset 2: Modern Renewable Consumption
    elif dataset_option == "2. Modern Renewable Consumption":
        df = data_dict['modern_consumption']
        st.subheader("⚡ Modern Renewable Consumption")
        st.markdown("""
        **Deskripsi:** Dataset ini berisi data konsumsi energi terbarukan modern (solar, wind, hydro, dll) dalam satuan TWh.
        
        **Variabel Utama:**
        - `Total_Renewable_TWh`: Total konsumsi energi terbarukan (Terawatt-hour)
        """)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Baris", f"{len(df):,}")
        with col2:
            st.metric("Rentang Tahun", f"{int(df['Year'].min())} - {int(df['Year'].max())}")
        with col3:
            st.metric("Jumlah Negara", df['Entity'].nunique())
        
        st.markdown("#### 🔍 Preview Data")
        st.dataframe(df.head(10), use_container_width=True)
        
        st.markdown("#### 📈 Statistik Deskriptif")
        st.dataframe(df.describe(), use_container_width=True)
    
    # Dataset 3: Modern Renewable Production
    elif dataset_option == "3. Modern Renewable Production":
        df = data_dict['modern_prod']
        st.subheader("🏭 Modern Renewable Production")
        st.markdown("""
        **Deskripsi:** Dataset ini berisi data produksi energi terbarukan modern per negara.
        
        **Fokus:** Produksi energi dari sumber terbarukan seperti solar, wind, hydro, geothermal, dll.
        """)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Baris", f"{len(df):,}")
        with col2:
            st.metric("Rentang Tahun", f"{int(df['Year'].min())} - {int(df['Year'].max())}")
        with col3:
            st.metric("Jumlah Negara", df['Entity'].nunique())
        
        st.markdown("#### 🔍 Preview Data")
        st.dataframe(df.head(10), use_container_width=True)
        
        st.markdown("#### 📈 Statistik Deskriptif")
        st.dataframe(df.describe(), use_container_width=True)
    
    # Dataset 4: Share Electricity Renewables
    elif dataset_option == "4. Share Electricity Renewables":
        df = data_dict['share_electricity']
        st.subheader("💡 Share Electricity Renewables")
        st.markdown("""
        **Deskripsi:** Dataset ini berisi persentase pembangkit listrik dari sumber energi terbarukan.
        
        **Variabel Utama:**
        - `Share_Electricity_Renewables`: Persentase listrik dari energi terbarukan (%)
        """)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Baris", f"{len(df):,}")
        with col2:
            st.metric("Rentang Tahun", f"{int(df['Year'].min())} - {int(df['Year'].max())}")
        with col3:
            st.metric("Jumlah Negara", df['Entity'].nunique())
        
        st.markdown("#### 🔍 Preview Data")
        st.dataframe(df.head(10), use_container_width=True)
        
        st.markdown("#### 📈 Statistik Deskriptif")
        st.dataframe(df.describe(), use_container_width=True)
    
    # Dataset 5: CO2 Emissions
    elif dataset_option == "5. CO₂ Emissions":
        df = data_dict['co2']
        st.subheader("🏭 CO₂ Emissions")
        st.markdown("""
        **Deskripsi:** Dataset ini berisi data emisi karbon dioksida (CO₂) per negara dalam satuan kiloton.
        
        **Variabel Utama:**
        - `CO2_Emissions_kt`: Emisi CO₂ (kiloton)
        """)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Baris", f"{len(df):,}")
        with col2:
            st.metric("Rentang Tahun", f"{int(df['Year'].min())} - {int(df['Year'].max())}")
        with col3:
            st.metric("Jumlah Negara", df['Entity'].nunique())
        
        st.markdown("#### 🔍 Preview Data")
        st.dataframe(df.head(10), use_container_width=True)
        
        st.markdown("#### 📈 Statistik Deskriptif")
        st.dataframe(df.describe(), use_container_width=True)
    
    # Dataset 6: GDP
    elif dataset_option == "6. GDP (Produk Domestik Bruto)":
        df = data_dict['gdp']
        st.subheader("💰 GDP (Produk Domestik Bruto)")
        st.markdown("""
        **Deskripsi:** Dataset ini berisi data Produk Domestik Bruto (GDP) per negara dalam US Dollar.
        
        **Variabel Utama:**
        - `GDP`: Produk Domestik Bruto (US$)
        """)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Baris", f"{len(df):,}")
        with col2:
            st.metric("Rentang Tahun", f"{int(df['Year'].min())} - {int(df['Year'].max())}")
        with col3:
            st.metric("Jumlah Negara", df['Entity'].nunique())
        
        st.markdown("#### 🔍 Preview Data")
        st.dataframe(df.head(10), use_container_width=True)
        
        st.markdown("#### 📈 Statistik Deskriptif")
        st.dataframe(df.describe(), use_container_width=True)
    
    # Dataset 7: Population
    elif dataset_option == "7. Population (Populasi)":
        df = data_dict['population']
        st.subheader("👥 Population (Populasi)")
        st.markdown("""
        **Deskripsi:** Dataset ini berisi data jumlah penduduk per negara.
        
        **Variabel Utama:**
        - `Population`: Jumlah penduduk
        """)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Baris", f"{len(df):,}")
        with col2:
            st.metric("Rentang Tahun", f"{int(df['Year'].min())} - {int(df['Year'].max())}")
        with col3:
            st.metric("Jumlah Negara", df['Entity'].nunique())
        
        st.markdown("#### 🔍 Preview Data")
        st.dataframe(df.head(10), use_container_width=True)
        
        st.markdown("#### 📈 Statistik Deskriptif")
        st.dataframe(df.describe(), use_container_width=True)

# ===== HALAMAN VISUALISASI EDA =====
elif menu == "📈 Visualisasi EDA":
    st.header("📈 Visualisasi EDA")

    # Pastikan data bersih
    df_viz = df_all[['GDP', 'Population', 'Renewable_Share_Energy',
                     'Share_Electricity_Renewables', 'Total_Renewable_TWh', 'CO2_Emissions_kt']].dropna()

    # Inisialisasi tab
    tab_gdp, tab_pop, tab_energy, tab_electric = st.tabs([
        "GDP vs CO₂", 
        "Populasi vs CO₂", 
        "Energi Terbarukan vs CO₂", 
        "Share Listrik Terbarukan vs CO₂",
    ])

    # ===================== TAB 1 =====================
    with tab_gdp:
        st.subheader("Hubungan PDB (GDP) dan Emisi CO₂")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.scatterplot(data=df_viz, x="GDP", y="CO2_Emissions_kt", alpha=0.6, ax=ax)
        sns.regplot(data=df_viz, x="GDP", y="CO2_Emissions_kt", scatter=False, color="red", ax=ax)
        ax.set_title("Hubungan antara GDP dan Emisi CO₂ per Negara", fontsize=14)
        ax.set_xlabel("GDP (US$)")
        ax.set_ylabel("Emisi CO₂ (kt)")
        st.pyplot(fig)

        corr = df_viz['GDP'].corr(df_viz['CO2_Emissions_kt'])
        st.metric("Korelasi Pearson", f"{corr:.3f}")
        if corr > 0.5:
            st.success("✅ H1 TERBUKTI: Korelasi positif kuat antara PDB dan emisi CO₂")
        else:
            st.warning("ℹ️ Korelasi lemah atau negatif antara PDB dan emisi CO₂.")

    # ===================== TAB 2 =====================
    with tab_pop:
        st.subheader("Hubungan Populasi dan Emisi CO₂")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.scatterplot(data=df_viz, x="Population", y="CO2_Emissions_kt", alpha=0.6, ax=ax)
        sns.regplot(data=df_viz, x="Population", y="CO2_Emissions_kt", scatter=False, color="red", ax=ax)
        ax.set_title("Hubungan antara Populasi dan Emisi CO₂", fontsize=14)
        ax.set_xlabel("Populasi")
        ax.set_ylabel("Emisi CO₂ (kt)")
        st.pyplot(fig)

        corr = df_viz['Population'].corr(df_viz['CO2_Emissions_kt'])
        st.metric("Korelasi Pearson", f"{corr:.3f}")
        if corr > 0:
            st.success("✅ Populasi besar cenderung meningkatkan emisi CO₂.")
        else:
            st.warning("ℹ️ Populasi tidak berpengaruh signifikan terhadap emisi CO₂.")

    # ===================== TAB 3 =====================
    with tab_energy:
        st.subheader("Pengaruh Energi Terbarukan terhadap Emisi CO₂")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.scatterplot(data=df_viz, x="Total_Renewable_TWh", y="CO2_Emissions_kt", alpha=0.6, ax=ax)
        sns.regplot(data=df_viz, x="Total_Renewable_TWh", y="CO2_Emissions_kt", scatter=False, color="red", ax=ax)
        ax.set_title("Konsumsi Energi Terbarukan vs Emisi CO₂", fontsize=14)
        ax.set_xlabel("Total Konsumsi Energi Terbarukan (TWh)")
        ax.set_ylabel("Emisi CO₂ (kt)")
        st.pyplot(fig)

        corr = df_viz['Total_Renewable_TWh'].corr(df_viz['CO2_Emissions_kt'])
        st.metric("Korelasi Pearson", f"{corr:.3f}")
        if corr < 0:
            st.success("✅ Korelasi negatif: semakin tinggi energi terbarukan, semakin rendah emisi CO₂.")
        else:
            st.warning("⚠️ Korelasi positif: konsumsi energi hijau belum menekan emisi CO₂ secara global.")

    # ===================== TAB 4 =====================
    with tab_electric:
        st.subheader("Share Listrik Terbarukan terhadap Emisi CO₂")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.scatterplot(data=df_viz, x="Share_Electricity_Renewables", y="CO2_Emissions_kt", alpha=0.6, ax=ax)
        sns.regplot(data=df_viz, x="Share_Electricity_Renewables", y="CO2_Emissions_kt", scatter=False, color="red", ax=ax)
        ax.set_title("Porsi Listrik Terbarukan vs Emisi CO₂", fontsize=14)
        ax.set_xlabel("Persentase Listrik dari Energi Terbarukan (%)")
        ax.set_ylabel("Emisi CO₂ (kt)")
        st.pyplot(fig)

        corr = df_viz['Share_Electricity_Renewables'].corr(df_viz['CO2_Emissions_kt'])
        st.metric("Korelasi Pearson", f"{corr:.3f}")
        if corr < 0:
            st.success("✅ Korelasi negatif: peningkatan listrik terbarukan menurunkan emisi CO₂.")
        else:
            st.warning("⚠️ Korelasi positif lemah: pengaruh listrik hijau belum signifikan di semua negara.")

# ===== HALAMAN VISUALISASI LANJUTAN =====
elif menu == "📊 Visualisasi Data Lanjutan":
    st.header("📊 Visualisasi Pengaruh Energi dan Listrik Terbarukan terhadap Emisi CO₂")

    st.markdown("""
    Halaman ini menampilkan tiga analisis utama yang diambil dari hasil penelitian:
    1. **Konsumsi energi terbarukan** dan hubungannya dengan tingkat emisi CO₂.  
    2. **Porsi listrik terbarukan** dan pengaruhnya terhadap penurunan emisi karbon.  
    3. **Heatmap korelasi** untuk melihat keterkaitan antar variabel utama.
    """)

    # ==============================
    # Gunakan data bersih
    # ==============================
    df_viz = df_all[['GDP', 'Population', 'Renewable_Share_Energy',
                     'Share_Electricity_Renewables', 'Total_Renewable_TWh',
                     'CO2_Emissions_kt']].replace([np.inf, -np.inf], np.nan).dropna()

    # ======================================================
    # 1️⃣ Konsumsi Energi Terbarukan vs Emisi CO₂
    # ======================================================
    st.subheader("🌿 Rata-rata Emisi CO₂ berdasarkan Konsumsi Energi Terbarukan")

    df_viz['Renewable_Bin'] = pd.cut(
        df_viz['Renewable_Share_Energy'],
        bins=[0, 20, 40, 60, 80, 100],
        labels=['0–20%', '21–40%', '41–60%', '61–80%', '81–100%']
    )

    avg_emission = df_viz.groupby('Renewable_Bin')['CO2_Emissions_kt'].mean().reset_index()

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(data=avg_emission, x='Renewable_Bin', y='CO2_Emissions_kt', color='lightgreen', ax=ax)
    ax.set_title("Rata-rata Emisi CO₂ berdasarkan Konsumsi Energi Terbarukan", fontsize=12)
    ax.set_xlabel("Persentase Energi Terbarukan (%)")
    ax.set_ylabel("Rata-rata Emisi CO₂ (kt)")
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    st.pyplot(fig)

    st.info("""
    📖 **Interpretasi:**
    - Kelompok **“0–20%”** (energi terbarukan rendah) memiliki rata-rata emisi CO₂ tertinggi, >600.000 kt.
    - Semakin tinggi persentase energi terbarukan, **semakin rendah emisi CO₂**.
    - Kelompok 41–60% dan 61–80% menunjukkan penurunan yang konsisten.
    - Pada **81–100%**, emisi mendekati nol — menandakan negara dengan bauran energi hijau tinggi menghasilkan emisi sangat rendah.
    """)

    st.markdown("---")

    # ======================================================
    # 2️⃣ Listrik Terbarukan vs Emisi CO₂
    # ======================================================
    st.subheader("💧 Rata-rata Emisi CO₂ berdasarkan Porsi Listrik Terbarukan")

    df_viz['Electricity_Bin'] = pd.cut(
        df_viz['Share_Electricity_Renewables'],
        bins=[0, 20, 40, 60, 80, 100],
        labels=['0–20%', '21–40%', '41–60%', '61–80%', '81–100%']
    )

    avg_electric = df_viz.groupby('Electricity_Bin')['CO2_Emissions_kt'].mean().reset_index()

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(data=avg_electric, x='Electricity_Bin', y='CO2_Emissions_kt', color='skyblue', ax=ax)
    ax.set_title("Rata-rata Emisi CO₂ berdasarkan Porsi Listrik Terbarukan", fontsize=12)
    ax.set_xlabel("Persentase Listrik Terbarukan (%)")
    ax.set_ylabel("Rata-rata Emisi CO₂ (kt)")
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    st.pyplot(fig)

    st.info("""
    📖 **Interpretasi:**
    - Pola serupa juga terlihat pada sektor listrik.
    - Negara dengan **porsi listrik terbarukan rendah (0–20%)** menghasilkan emisi yang tinggi.
    - Ketika kontribusi listrik terbarukan meningkat di atas 60%, **emisi CO₂ menurun tajam**.
    - Ini menunjukkan bahwa **transisi energi listrik ke sumber terbarukan** berperan besar dalam mitigasi perubahan iklim.
    """)

    st.markdown("---")

    # ======================================================
    # 3️⃣ Heatmap Korelasi antar Variabel
    # ======================================================
    st.subheader("🔥 Heatmap Korelasi antar Variabel Utama")

    corr_cols = ['GDP', 'Population', 'Renewable_Share_Energy',
                 'Share_Electricity_Renewables', 'Total_Renewable_TWh', 'CO2_Emissions_kt']

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df_viz[corr_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f",
                linewidths=0.5, center=0, ax=ax)
    ax.set_title("Korelasi antar Variabel Utama", fontsize=13)
    st.pyplot(fig)

    st.info("""
    📊 **Interpretasi Heatmap:**
    - **GDP dan Populasi** memiliki korelasi positif yang kuat terhadap **emisi CO₂** → pertumbuhan ekonomi dan jumlah penduduk mendorong peningkatan emisi.  
    - **Energi Terbarukan (Renewable_Share_Energy)** dan **Listrik Terbarukan** menunjukkan korelasi negatif dengan **emisi CO₂**, meski belum terlalu besar secara global.  
    - Korelasi negatif ini menunjukkan bahwa peningkatan porsi energi hijau **berpotensi menekan emisi karbon** di masa depan.
    """)

# ===== HALAMAN PREDIKSI =====
elif menu == "🔮 Prediksi":
    st.header("🔮 Prediksi Emisi CO₂")
    
    st.markdown("Masukkan nilai untuk memprediksi emisi CO₂:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        gdp_input = st.number_input("GDP (US$)", min_value=0.0, value=1e12, format="%.2e")
        population_input = st.number_input("Populasi", min_value=0, value=100000000)
        renewable_share = st.slider("Renewable Share Energy (%)", 0.0, 100.0, 20.0)
    
    with col2:
        electricity_renewable = st.slider("Share Electricity Renewables (%)", 0.0, 100.0, 30.0)
        total_renewable = st.number_input("Total Renewable (TWh)", min_value=0.0, value=500.0)
    
    if st.button("🔍 Prediksi Emisi CO₂", type="primary"):
        # Persiapan model (simplified untuk demo)
        features = ['GDP', 'Population', 'Renewable_Share_Energy', 
                    'Share_Electricity_Renewables', 'Total_Renewable_TWh']
        df_model = df_all[features + ['CO2_Emissions_kt']].dropna()
        X = df_model[features]
        y = df_model['CO2_Emissions_kt']
        
        # Train models
        rf_model = RandomForestRegressor(n_estimators=200, random_state=42)
        rf_model.fit(X, y)
        
        xgb_model = XGBRegressor(n_estimators=300, learning_rate=0.05, random_state=42)
        xgb_model.fit(X, y)
        
        # Prediksi
        input_data = pd.DataFrame([[gdp_input, population_input, renewable_share, 
                                   electricity_renewable, total_renewable]], 
                                 columns=features)
        
        pred_rf = rf_model.predict(input_data)[0]
        pred_xgb = xgb_model.predict(input_data)[0]
        
        st.markdown("---")
        st.subheader("Hasil Prediksi:")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Random Forest", f"{pred_rf:,.0f} kt")
        with col2:
            st.metric("XGBoost", f"{pred_xgb:,.0f} kt")
        with col3:
            st.metric("Rata-rata", f"{(pred_rf + pred_xgb)/2:,.0f} kt")

# Footer
st.markdown("---")
st.markdown("**Dashboard Prediksi Emisi CO₂ Global** | Kelompok 5 SDGs 13 | 2024")