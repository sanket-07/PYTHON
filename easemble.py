import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report

iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

base_models = [("KNN" ,KNeighborsClassifier(n_neighbors=5)),
               ("DTC",DecisionTreeClassifier(max_depth=3,random_state=42)),
               ("LogR)",LogisticRegression(max_iter=200))]

meta_model = LogisticRegression(max_iter=1000)

stacking_model = StackingClassifier(estimators=base_models, final_estimator=meta_model,cv=5)
stacking_model.fit(X_train, y_train)
y_pred = stacking_model.predict(X_test)

print(f"Accuracy : {accuracy_score(y_test, y_pred)}")
print(f"Confusion Matrix :  {confusion_matrix(y_test, y_pred)}")
print(f"Classification Report : \n {classification_report(y_test, y_pred)}")
