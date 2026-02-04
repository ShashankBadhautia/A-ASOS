import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.lines import lineStyles
from sklearn.preprocessing import MinMaxScaler

#Loading test data
X_test = np.load("data/processed/X_test.npy")
y_test = np.load("data/processed/y_test.npy")

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test=  torch.tensor(y_test, dtype=torch.float32)

# Reloading Trained LSTM Model

import torch.nn as nn

class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=50, batch_first=True)
        self.fc = nn.Linear(50,1)
    def forward(self, x):
        lstm_out , _ = self.lstm(x)
        last_step = lstm_out[:,-1,:]
        return self.fc(last_step)


model = LSTMModel()
model.load_state_dict(torch.load("ai_models/saved_models/lstm_model.pt"))
model.eval()

with torch.no_grad():
    predictions = model(X_test).squeeze().numpy()
    actual = y_test.numpy()

# Loading back value ranging in (0,1) back to real values "electricity_kwh"

import pandas as pd

raw_df = pd.read_csv("data/raw/campus_energy.csv")

scaler = MinMaxScaler()
scaler.fit(raw_df[["electricity_kwh"]])

pred_kwh = scaler.inverse_transform(predictions.reshape(-1,1))
actual_kwh = scaler.inverse_transform(actual.reshape(-1,1))

#Mean absolute erroe
from sklearn.metrics import mean_absolute_error

mae = mean_absolute_error(actual_kwh, pred_kwh)
print(f"Mean absolute error: {mae:.2f} kWh")

# Predict peaks
peak_threshold = 80  # kWh
peak_hours = np.where(pred_kwh.flatten() > peak_threshold)[0]
print("Predicted peak hours:", peak_hours[:5])

if len(peak_hours) > 0:
    print(
        "⚠️ AI Alert: High electricity demand predicted. "
        "Recommended action: reduce non-critical loads."
    )
else:
    print("✅ Usage within normal range.")


#Plot actual vs predicted graph

plt.figure(figsize=(12,4))
plt.plot(actual_kwh, label="Actual_usage", color= "black")
plt.plot(pred_kwh, label = "Predicted Usage", linestyle="dashed")

plt.title("Actual vs Predicted usage of the Ai model")
plt.xlabel("Time(hrs")
plt.ylabel("Electricity(kWh)")
plt.legend()
plt.show()

