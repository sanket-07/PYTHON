import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

x , y = make_blobs(n_samples=300, centers=3, cluster_std=1.0, random_state=42)
df = pd.DataFrame(x, columns=["feature1", "feature2"])
plt.figure(figsize=(6,4))
plt.scatter(df["feature1"], df["feature2"])
plt.xlabel("feature 1")
plt.ylabel("feature 2")
plt.title("Original Data points")
plt.show()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

k = 3
Kmeans = KMeans(n_clusters=k, random_state=42)
Kmeans.fit(X_scaled)
labels = Kmeans.labels_
centroids = Kmeans.cluster_centers_


plt.figure(figsize=(6,4))
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=labels, cmap='jet', alpha=0.7)

plt.scatter(centroids[:, 0], centroids[:, 1], color='red', marker='X', s=200, label='Centroids')
plt.xlabel("feature 1")
plt.ylabel("feature 2")
plt.title('KMeans')
plt.legend()
plt.show()