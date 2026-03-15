import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest 

data= pd.read_csv("heartRateData.csv")
model=IsolationForest(contamination=0.2,random_state=42)

data["anomaly"]=model.fit_predict(data[["heart_rate"]])

print(data)

colors=data["anomaly"].map({1:"blue",-1:"red"})

plt.scatter(data.index,data["heart_rate"],c=colors)

plt.xlabel("Reading Number")
plt.ylabel("Heart rate (BPM)")
plt.title("Heart Rate Anomaly Detection")

plt.show()