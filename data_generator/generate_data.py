import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 

hours = 24 * 30
time = np.arange(hours)

baseload = 50 + 30 * np.sin(2 * np.pi * time / 24)

noise = np.random.normal(0, 5, hours)

spikes = np.zeros(hours)
spike_hours = np.random.choice(hours, 5,replace=False)
spikes[spike_hours] = 40

electricity_usage = baseload + noise + spikes

df = pd.DataFrame({
    "hour":time,
    "electricity_kwh":electricity_usage
})

df.to_csv("data/raw/campus_energy.csv", index=False)

plt.figure(figsize=(12, 4))
plt.plot(df["electricity_kwh"])
plt.title("Simulated Campus Electricity Usage")
plt.xlabel("Hour")
plt.ylabel("kWh")
plt.show()


