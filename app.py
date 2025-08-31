# src/app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from fault_system import FaultDetectionSystem

# ========================
# Load Datasets (Fixed)
# ========================
datasets = {
    "96INTVL": pd.read_csv("data/96INTVL.csv"),
    "Dataset_B": pd.read_csv("data/dataset_B.csv"),
    "Shuffled": pd.read_csv("data/shuffled_dataset.csv"),
    "Final": pd.read_csv("data/final_Dataset.csv"),
    "Feature_Selected": pd.read_excel("data/DataSet_Feature_Selected_1.xlsx"),
}

fds = FaultDetectionSystem()

st.set_page_config(page_title="Power Station Fault Detection", layout="wide")
st.title("⚡ Power Station Fault Detection & Predictive Maintenance")

# Sidebar selection
dataset_name = st.sidebar.selectbox("Choose Dataset", list(datasets.keys()))
df = datasets[dataset_name]
st.write(f"### 📊 Preview of {dataset_name} Dataset")
st.dataframe(df.head())

# ========================
# Fault Detection
# ========================
st.subheader("🔍 Fault Detection (Isolation Forest)")
fds.train_isolation_forest(df)
labels = fds.detect_faults(df)
df['Fault_Label'] = labels

fig, ax = plt.subplots()
ax.plot(df['Fault_Label'].map({"Normal": 0, "Fault": 1}), marker="o")
ax.set_title(f"Fault Detection Results - {dataset_name}")
ax.set_ylabel("0=Normal, 1=Fault")
st.pyplot(fig)

# ========================
# Predictive Shutdown
# ========================
st.subheader("⚠ Predictive Shutdown (LSTM)")
fds.train_predictive_model(df)
shutdown_preds = fds.predict_shutdown(df)
df['Shutdown_Prediction'] = shutdown_preds

fig2, ax2 = plt.subplots()
ax2.plot(df['Shutdown_Prediction'].map({"Low Risk": 0, "High Risk": 1}))
ax2.set_title(f"Shutdown Risk Prediction - {dataset_name}")
ax2.set_ylabel("0=Low Risk, 1=High Risk")
st.pyplot(fig2)

st.success(f"✅ Analysis Completed for {dataset_name}")
