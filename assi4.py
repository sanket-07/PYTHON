import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

data = {
    'F1': [1,2,3,4,5,6,7,8,9,10],
    'F2': [2,4,6,8,10,12,14,16,18,20],
    'F3': [3,6,9,12,15,18,21,24,27,30],
    'Y':  [10,20,30,40,50,60,70,80,90,100]
}

df = pd.DataFrame(data)
print(df)

X = df[['F1','F2','F3']]
y = df['Y']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = ElasticNet(alpha=0.1, l1_ratio=0.5)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("R2 Score:", r2_score(y_test, y_pred))

plt.figure(figsize=(7,5))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Output")
plt.ylabel("Predicted Output")
plt.title("Actual vs Predicted Output")
plt.show()

plt.figure(figsize=(7,5))
plt.bar(X.columns, model.coef_)
plt.xlabel("Features")
plt.ylabel("Coefficient Value")
plt.title("Elastic Net Feature Coefficients")
plt.show()
