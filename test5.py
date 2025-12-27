import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score

iris = datasets.load_iris()
X = iris.data
y = iris.target
df = pd.DataFrame(X, columns=iris.feature_names)
df['target'] = y
print(df.head())
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = SVC()
param_grid = {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 0.1,1]
}
grid = GridSearchCV(model, param_grid, cv=5, scoring='accuracy')
grid.fit(X_train, y_train)

print(f"Best Parameters: {grid.best_params_}")
y_pred = grid.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"Accuracy scorce : {accuracy_score(y_test, y_pred)}")

pre = precision_score(y_test, y_pred, average='macro')
print(f"Precision scorce  : {pre}")

rec = recall_score(y_test, y_pred, average='macro')
print(f"Recall scorce  : {rec}")

results = pd.DataFrame(grid.cv_results_)
plt.figure(figsize=(7,5))
plt.plot(results['mean_test_score'],marker='o',color='purple')
plt.title("Grid CV")
plt.xlabel("Parameter  Index")
plt.ylabel("Mean CV Accuracy")
plt.grid(True)
plt.show()



