import pandas as pd 
import numpy as np 
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("data/raw/campus_energy.csv")

scaler = MinMaxScaler()
df["electricity_kwh"] = scaler.fit_transform(df[["electricity_kwh"]])

def create_sequences(data, window_size=24):
    X=[]
    y=[]
    for i in range(len(data)-window_size):
        X.append(data[i:i+window_size])
        y.append(data[i+window_size])
    return np.array(X), np.array(y)

values = df["electricity_kwh"].values
X,y = create_sequences(values)

X=X.reshape((X.shape[0],X.shape[1], 1))

split = int(len(X)*0.8)
X_train, y_train = X[:split], y[:split]
X_test, y_test = X[split:], y[split:]

np.save("data/processed/X_train.npy", X_train)
np.save("data/processed/y_train.npy", y_train)
np.save("data/processed/X_test.npy", X_test)
np.save("data/processed/y_test.npy", y_test)
