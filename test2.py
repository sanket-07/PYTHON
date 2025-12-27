import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

X, y = make_regression(
    n_samples=100, n_features=1,
    noise=10, random_state=42
)
df = pd.DataFrame(X, columns=["x"])
df["y"] = y

print(df.head())
print(df.describe())

plt.figure(figsize=(7,5))
plt.scatterplot(df["X"],df["y"])
plt.xlabel("Feature X")
plt.ylabel("Target y")
plt.show()

X_train, X_test, y_train, y_test = train_test_split(df[["X"]],df[["y"]],test_size=0.2, random_state=42)
model=LinearRegression()
model.fit(X_train,y_train)

print(f"Slope (a) : {model.coef_[0]}")
print(f"Intercept (b) : {model.intercept_}")
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test,y_pred)
rmse = np.sqrt(mse)

print(f"MSE : {mse}")
print(f"RMSE : {rmse}")

x_line = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
y_line = model.predict(x_line)

plt.figure(figsize=(7,5))
plt.scatter(df["X"],df["y"], alpha=0.5, label=" Actual Data ")
plt.plot(x_line, y_line, color='red',linewidth=2, label=" Regression Line ")
plt.xlabel("Feature X")
plt.ylabel("Target y")
plt.title("SLR")
plt.legend()
plt.show()

residuals = y_test - y_pred
plt.figure(figsize=(7,5))
sns.histplot(residuals, kde=True)
plt.xlabel("Residuals Error")
plt.title("Residuals Distribution")
plt.show()
