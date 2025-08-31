# src/fault_system.py
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense

class FaultDetectionSystem:
    def __init__(self):
        self.if_model = IsolationForest(contamination=0.05, random_state=42)
        self.scaler = StandardScaler()
        self.lstm_model = None

    def train_isolation_forest(self, df):
        """Train Isolation Forest on numeric data"""
        df_scaled = self.scaler.fit_transform(df.select_dtypes(include=[np.number]))
        self.if_model.fit(df_scaled)

    def detect_faults(self, df):
        """Predict Fault/Normal labels"""
        df_scaled = self.scaler.transform(df.select_dtypes(include=[np.number]))
        preds = self.if_model.predict(df_scaled)
        return ["Fault" if p == -1 else "Normal" for p in preds]

    def train_predictive_model(self, df):
        """Train LSTM for shutdown risk prediction"""

        # ✅ Use only numeric columns
        X = df.drop(columns=['Label'], errors='ignore')
        X = X.select_dtypes(include=[np.number]).values

        # Handle labels
        if 'Label' in df.columns:
            y = df['Label'].map({"Good": 0, "Bad": 1}).values
        else:
            y = np.random.randint(0, 2, size=len(df))  # fallback

        # Scale & reshape
        X = self.scaler.fit_transform(X)
        X = X.reshape((X.shape[0], 1, X.shape[1]))

        # Build & train LSTM
        model = Sequential()
        model.add(LSTM(50, input_shape=(X.shape[1], X.shape[2])))
        model.add(Dense(1, activation='sigmoid'))
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

        model.fit(X, y, epochs=5, batch_size=16, verbose=0)
        self.lstm_model = model
        return model

    def predict_shutdown(self, df):
        """Predict shutdown (High/Low risk)"""
        # ✅ Only numeric features
        X = df.drop(columns=['Label'], errors='ignore')
        X = X.select_dtypes(include=[np.number]).values

        X = self.scaler.transform(X)
        X = X.reshape((X.shape[0], 1, X.shape[1]))

        preds = self.lstm_model.predict(X)
        return ["High Risk" if p > 0.5 else "Low Risk" for p in preds]
