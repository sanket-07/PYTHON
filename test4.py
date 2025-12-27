import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


diabetes = datasets.load_diabetes()
X = diabetes.data
y = diabetes.target

feature_names = diabetes.feature_names
df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
df['target'] = diabetes.target

print(df.head())
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2, random_state=42)  

model=LinearRegression()
model.fit(X_train,y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nMean Squared Error: {mse:.2f}")
print(f"R^2 Score: {r2:.3f}")

plt.scatter(y_test, y_pred, alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--',linewidth=2)

plt.xlabel("Actual Target ")
plt.ylabel("Predicted Target Values")
plt.title("Predicted vs Actual  Values")
plt.show()
