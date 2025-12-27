import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Load data (use first two features for easy 2D plotting)
iris = load_iris()
X = iris.data[:, :2]   # only sepal length & sepal width
y = iris.target

# train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# feature scaling (fit on train, transform on test)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# KNN (on 2 features)
k = 5
knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(X_train, y_train)

# dataframe for inspection (original unscaled values)
df = pd.DataFrame(iris.data[:, :2], columns=iris.feature_names[:2])
df['species'] = iris.target
df['species_name'] = df['species'].apply(lambda x: iris.target_names[x])

# print some samples (use defined variables)
print("First 5 rows (original features):")
print(df.head())

print("\nFirst 5 X_train (scaled):")
print(X_train[:5])
print("\nFirst 5 y_train:")
print(y_train[:5])

# predictions & accuracy
y_pred = knn.predict(X_test)
print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")

# For decision boundary grid (using same scaled feature space)
x_min, x_max = X_train[:, 0].min() - 1, X_train[:, 0].max() + 1
y_min, y_max = X_train[:, 1].min() - 1, X_train[:, 1].max() + 1

xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
grid = np.c_[xx.ravel(), yy.ravel()]  # each row = [feat1, feat2]
Z = knn.predict(grid)
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8,6))
plt.contourf(xx, yy, Z, alpha=0.3)
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, edgecolors='k', label='Train data')
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, marker='x', s=100, label='Test data')
plt.xlabel("sepal length (scaled)")
plt.ylabel("sepal width (scaled)")
plt.title(f"KNN (k={k}) on first two features")
plt.legend()
plt.show()
