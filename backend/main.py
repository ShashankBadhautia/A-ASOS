import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from fastapi import FastAPI

import sys
import os

from ai_models.train_lstm import predictions

# Adds the parent directory (A-ASOS) to the search path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.preprocessing import MinMaxScaler
from policy_engine.rules import decide_policy

class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=50, batch_first=True)
        self.fc = nn.Linear(50, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_step = lstm_out[:, -1, :]
        return self.fc(last_step)

model = LSTMModel()
model.load_state_dict(torch.load("ai_models/saved_models/lstm_model.pt"))
model.eval()

raw_df = pd.read_csv("data/raw/campus_energy.csv")

scaler = MinMaxScaler()
scaler.fit(raw_df[["electricity_kwh"]])


app = FastAPI(
    title="A-ASOS – Aura's Adaptive Sustainability OS",
    description="AI-driven electricity demand forecasting and policy engine",
    version="0.1"
)

@app.get("/predict")

def predict_next_day():
    """
    Predict next 24 hours of electricity usage
    and return ASOS policy decision
    """
    # Load latest known data
    df = pd.read_csv("data/raw/campus_energy.csv")
    recent_data = df["electricity_kwh"].values[-24:]

    #normalise
    recent_scaled = scaler.transform(recent_data.reshape(-1,1))
    X_input = recent_scaled.rehsape(1,24,1)

    X_input = torch.tensor(X_input , dtype= torch.float32)

    #predict next 24 hours
    predictions = []

    with torch.no_grad():
        pred = model(X_input).item()
        predictions.append(pred)

        # Slide window
        X_input = torch.cat(
            (X_input[:, 1:, :], torch.tensor([[[pred]]], dtype=torch.float32)),
            dim= 1
        )

    # Convert back to kWh
    pred_kwh = scaler.inverse_transform(
        np.array(predictions).reshape(-1,1)
    ).flatten()

    #ASOS decision
    policy = decide_policy(pred_kwh)

    return {
        "predicted_usage_kwh": pred_kwh.tolist(),
        "risk_level": policy["risk"],
        "recommended_action": policy["action"],
        "expected_savings": policy["expected_savings"],
        "ai_explanation": policy["explanation"]
    }