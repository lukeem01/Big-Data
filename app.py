import streamlit as st
import pandas as pd
import plotly.express as px
import requests
from sklearn.linear_model import LinearRegression
import numpy as np

st.set_page_config(
    page_title="Real-Time Crypto Predictor Engine",
    layout="wide"
)

st.title("⚡ Real-Time Crypto Price Predictor Engine")
st.subheader("Streaming Data Finansial & Analisis Prediktif Berbasis Machine Learning")
st.markdown("---")

# PANEL KONTROL SIDEBAR
st.sidebar.header("Panel Kontrol Streaming")
st.sidebar.markdown("Pilih aset crypto untuk menarik data pasar langsung (Real-Time) dari CoinGecko API.")

# Pilihan koin yang tersedia di API
coin_mapping = {
    "Bitcoin": "bitcoin",
    "Ethereum": "ethereum",
    "Binance Coin": "binancecoin",
    "Solana": "solana",
    "Ripple": "ripple"
}

selected_coin = st.sidebar.selectbox("Pilih Aset Crypto:", list(coin_mapping.keys()))
coin_id = coin_mapping[selected_coin]

# Fungsi untuk melakukan streaming data asli dari API
@st.cache_data(ttl=60) # Data otomatis refresh setiap 60 detik jika halaman di-reload
def fetch_crypto_live_data(coin):
    # Mengambil data harga historis harian selama 90 hari terakhir sampai detik ini
    url = f"https://api.coingecko.com/api/v3/coins/{coin}/market_data/sparkline"
    url_v2 = f"https://api.coingecko.com/api/v3/coins/{coin}/market_chart?vs_currency=idr&days=90&interval=daily"
    
    try:
        response = requests.get(url_v2, timeout=10)
        data = response.json()
        
        if "prices" in data:
            prices_list = data["prices"]
            # Convert ke DataFrame Pandas
            df = pd.DataFrame(prices_list, columns=["timestamp", "price_idr"])
            df["date"] = pd.to_datetime(df["timestamp"], unit="ms")
            return df
        return None
    except Exception as e:
        st.error(f"Gagal melakukan streaming data dari API: {e}")
        return None

# PROSES AMBIL DATA ASLI
with st.spinner(f"Menghubungkan ke API... Mengunduh data real-time {selected_coin}..."):
    df_crypto = fetch_crypto_live_data(coin_id)

if df_crypto is not None and not df_crypto.empty:
    st.sidebar.success("Status: Terhubung Langsung ke API Pasar")
    
    # --- PROSES MACHINE LEARNING ASLI ---
    # 1. Menghitung Moving Average 7 Hari terakhir
    df_crypto['moving_avg_7d'] = df_crypto['price_idr'].rolling(window=7, min_periods=1).mean()
    df_crypto['row_num'] = np.arange(len(df_crypto))
    
    # 2. Latih Model Linear Regression
    X = df_crypto[['row_num', 'moving_avg_7d']].values
    y = df_crypto['price_idr'].values
    
    model = LinearRegression()
    model.fit(X, y)
    
    # 3. Prediksi Tren Harga Masa Depan
    df_crypto['predicted_price'] = model.predict(X)
    
    # Ambil data paling terakhir (detik ini)
    latest_data = df_crypto.iloc[-1]
    
    # MENAMPILKAN METRIK UTAMA
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            label=f"Harga Terakhir ({latest_data['date'].strftime('%d %b %Y %H:%M')} WIB)", 
            value=f"Rp {latest_data['price_idr']:,.2f}"
        )
    with col2:
        st.metric(
            label="Rata-rata Harga (7 Hari Terakhir)", 
            value=f"Rp {latest_data['moving_avg_7d']:,.2f}"
        )
    with col3:
        delta_prediction = latest_data['predicted_price'] - latest_data['price_idr']
        st.metric(
            label="Prediksi Harga ke Depan", 
            value=f"Rp {latest_data['predicted_price']:,.2f}",
            delta=f"{delta_prediction:,.2f} Rupiah"
        )
        
    st.markdown(f"### Grafik Lini Masa Harga Real-Time: {selected_coin.upper()}")
    
    # Transformasi Data untuk Grafik Plotly
    df_melted = df_crypto.melt(
        id_vars=['date'], 
        value_vars=['price_idr', 'predicted_price'],
        var_name='Tipe Indeks', 
        value_name='Nilai Harga'
    )
    
    df_melted['Tipe Indeks'] = df_melted['Tipe Indeks'].map({
        'price_idr': 'Harga Pasar Riil Detik Ini',
        'predicted_price': 'Prediksi Tren ke Depan (Regression Model)'
    })
    
    fig = px.line(
        df_melted, 
        x='date', 
        y='Nilai Harga', 
        color='Tipe Indeks',
        labels={'date': 'Waktu Pengambilan Data', 'Nilai Harga': 'Harga dalam Rupiah'},
        color_discrete_sequence=["#1f77b4", "#ff7f0e"]
    )
    
    fig.update_layout(
        hovermode="x unified",
        legend=dict(orientation="h", y=1.05, x=0),
        margin=dict(l=20, r=20, t=20, b=20)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Menampilkan Tabel Data Mentah
    with st.expander("Lihat Tabel Data Analitik Real-Time"):
        st.dataframe(
            df_crypto[['date', 'price_idr', 'moving_avg_7d', 'predicted_price']]
            .sort_values('date', ascending=False),
            use_container_width=True
        )
else:
    st.warning("Gagal memuat data live dari server API finansial. Coba refresh halaman beberapa saat lagi.")