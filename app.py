import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Sklearn & Imbalance-learn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             roc_auc_score, confusion_matrix, roc_curve, classification_report)
from imblearn.over_sampling import SMOTE

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Heart Disease AI", page_icon="❤️", layout="wide")

# --- FUNGSI UTAMA ---

@st.cache_data
def load_data():
    if os.path.exists('heart.csv'):
        return pd.read_csv('heart.csv')
    return None

def train_model(df):
    """Fungsi untuk melatih model seperti di model_training.py"""
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # SMOTE
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_res)
    X_test_scaled = scaler.transform(X_test)
    
    # Model SVM
    model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)
    model.fit(X_train_scaled, y_train_res)
    
    # Simpan File
    joblib.dump(model, 'svm_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(X.columns.tolist(), 'feature_names.pkl')
    
    return model, scaler, X_test_scaled, y_test

# --- SIDEBAR NAVIGASI ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Pilih Menu:", ["🏠 Home", "📊 Dataset & Training", "🔮 Prediksi Mandiri"])

df = load_data()

# --- HALAMAN 1: HOME ---
if page == "🏠 Home":
    st.title("❤️ Heart Disease Classification System")
    st.markdown("""
    Aplikasi ini menggunakan **Machine Learning (SVM)** untuk mendeteksi risiko penyakit jantung.
    
    **Langkah Penggunaan:**
    1. Pastikan file `heart.csv` tersedia.
    2. Masuk ke menu **Dataset & Training** untuk melatih model AI.
    3. Gunakan menu **Prediksi Mandiri** untuk memasukkan data pasien baru.
    """)
    
    if df is not None:
        st.success(f"✅ Dataset berhasil dimuat: {df.shape[0]} baris data.")
    else:
        st.error("❌ File 'heart.csv' tidak ditemukan! Silakan letakkan file di folder yang sama.")

# --- HALAMAN 2: DATASET & TRAINING ---
elif page == "📊 Dataset & Training":
    st.header("📊 Explorasi Data & Pelatihan Model")
    
    if df is not None:
        tab1, tab2 = st.tabs(["View Data", "Train Model"])
        
        with tab1:
            st.dataframe(df.head(10))
            st.write("Distribusi Target (0: Normal, 1: Sakit):")
            st.bar_chart(df['target'].value_counts())
            
        with tab2:
            if st.button("🚀 Mulai Latih Model SVM"):
                with st.spinner('Sedang melatih model dengan SMOTE & Scaling...'):
                    model, scaler, X_test_scaled, y_test = train_model(df)
                    
                    # Prediksi untuk evaluasi
                    y_pred = model.predict(X_test_scaled)
                    y_prob = model.predict_proba(X_test_scaled)[:, 1]
                    
                    st.success("✅ Model Berhasil Dilatih & Disimpan!")
                    
                    # Tampilkan Metrik
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Accuracy", f"{accuracy_score(y_test, y_pred)*100:.2f}%")
                    c2.metric("Precision", f"{precision_score(y_test, y_pred)*100:.2f}%")
                    c3.metric("Recall", f"{recall_score(y_test, y_pred)*100:.2f}%")
                    c4.metric("AUC Score", f"{roc_auc_score(y_test, y_prob):.3f}")
                    
                    # Confusion Matrix
                    fig, ax = plt.subplots()
                    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
                    plt.xlabel('Prediksi')
                    plt.ylabel('Aktual')
                    st.pyplot(fig)
    else:
        st.warning("Unggah 'heart.csv' terlebih dahulu.")

# --- HALAMAN 3: PREDIKSI ---
elif page == "🔮 Prediksi Mandiri":
    st.header("🔮 Input Data Pasien")
    
    # Cek apakah model sudah ada
    if os.path.exists('svm_model.pkl') and os.path.exists('scaler.pkl'):
        model = joblib.load('svm_model.pkl')
        scaler = joblib.load('scaler.pkl')
        
        with st.form("input_form"):
            col1, col2, col3 = st.columns(3)
            with col1:
                age = st.number_input("Usia", 1, 100, 50)
                sex = st.selectbox("Kelamin", [1, 0], format_func=lambda x: "Pria" if x==1 else "Wanita")
                cp = st.slider("Tipe Nyeri Dada (CP)", 0, 3, 1)
                trestbps = st.number_input("Tekanan Darah (trestbps)", 80, 200, 120)
            with col2:
                chol = st.number_input("Kolesterol", 100, 600, 200)
                fbs = st.selectbox("Gula Darah > 120", [0, 1])
                restecg = st.slider("Hasil EKG (restecg)", 0, 2, 0)
                thalach = st.number_input("Detak Jantung Maks (thalach)", 60, 220, 150)
            with col3:
                exang = st.selectbox("Angina Olahraga", [0, 1])
                oldpeak = st.number_input("Depresi ST (oldpeak)", 0.0, 6.0, 1.0)
                slope = st.slider("Slope ST", 0, 2, 1)
                ca = st.slider("Jumlah Pembuluh Darah (ca)", 0, 4, 0)
                thal = st.slider("Thalassemia", 0, 3, 2)
            
            submit = st.form_submit_button("Cek Hasil Prediksi")
            
        if submit:
            data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
            scaled_data = scaler.transform(data)
            prediction = model.predict(scaled_data)
            prob = model.predict_proba(scaled_data)[0]
            
            st.markdown("---")
            if prediction[0] == 1:
                st.error(f"⚠️ Hasil: **Positif Penyakit Jantung** (Probabilitas: {prob[1]*100:.1f}%)")
            else:
                st.success(f"✅ Hasil: **Negatif / Sehat** (Probabilitas: {prob[0]*100:.1f}%)")
                
    else:
        st.error("Model belum dilatih. Silakan ke menu 'Dataset & Training' terlebih dahulu.")

# Footer
st.sidebar.markdown("---")
st.sidebar.info("Framework: Streamlit\nModel: SVM\nData: Heart.csv")