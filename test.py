import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
iris = load_iris()
# train test split
X = iris.data[:, :2]   # only sepal length & sepal width
y = iris.target
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42)

# feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
x_test = scaler.fit_transform(X_test)

#KNN
k = 5
knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(X_train, y_train)

#accuracy
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target
df['species_name'] = df['species'].apply(lambda x: iris.target_names[x])
print(X[:5])
print(y[:5])    
print(df.head())
y_pred = knn.predict(X_test)
print(f"Accuracy: { accuracy_score(y_test, y_pred)}")

x_min, x_max = X_train[:, 0].min() - 1, X_train[:, 0].max() + 1
y_min, y_max = X_train[:, 1].min() - 1, X_train[:, 1].max() + 1

xx, yy = np.meshgrid(np.linspace(x_min, x_max,300), np.linspace(y_min, y_max,300))
Z = knn.predict(np.c_[xx.ravel(), yy.ravel() ])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(7,5))
plt.contourf(xx, yy, Z, alpha=0.3)
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, edgecolor='k', label='Train data')
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, edgecolors=k,marker='x', s=100, label='Test data')
plt.xlabel("sepal length")
plt.ylabel("sepal width")
plt.title("KNN (k=5)")
plt.legend()
plt.show()
