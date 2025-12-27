import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ----- create data -----
X, y = make_regression(
    n_samples=100, n_features=1,
    noise=10, random_state=42
)
df = pd.DataFrame(X, columns=["x"])
df["y"] = y

print(df.head())
print(df.describe())

# ----- scatter (use seaborn) -----
plt.figure(figsize=(7, 5))
sns.scatterplot(x=df["x"], y=df["y"])
plt.xlabel("Feature x")
plt.ylabel("Target y")
plt.title("Scatter of data")
plt.show()

# ----- train/test -----
X_train, X_test, y_train, y_test = train_test_split(
    df[["x"]], df["y"], test_size=0.2, random_state=42
)

# ----- model -----
model = LinearRegression()
model.fit(X_train, y_train)

# Coefficients
slope = float(model.coef_[0])
intercept = float(model.intercept_)
print(f"Slope (a)    : {slope:.6f}")
print(f"Intercept (b): {intercept:.6f}")

# ----- predictions & metrics -----
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"MSE  : {mse:.6f}")
print(f"RMSE : {rmse:.6f}")
print(f"R2   : {r2:.6f}")

# ----- regression line plot -----
x_line = np.linspace(df["x"].min(), df["x"].max(), 100).reshape(-1, 1)
y_line = model.predict(x_line)

plt.figure(figsize=(7, 5))
plt.scatter(df["x"], df["y"], alpha=0.5, label="Actual Data")
plt.plot(x_line, y_line, linewidth=2, label="Regression Line")
plt.xlabel("Feature x")
plt.ylabel("Target y")
plt.title("Simple Linear Regression")
plt.legend()
plt.show()

# ----- residuals -----
residuals = (y_test - y_pred).ravel()  # ensure 1D
plt.figure(figsize=(7, 5))
sns.histplot(residuals, kde=True)
plt.xlabel("Residuals")
plt.title("Residuals Distribution")
plt.show()
