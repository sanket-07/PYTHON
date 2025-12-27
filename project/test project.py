import pandas as pd
from sklearn.preprocessing import LabelEncoder
import matplotlib as plt
import seaborn as sns

df = pd.read_csv("project\spam.csv", encoding="latin-1")
print(df.head())
df.drop(columns=["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"],inplace=True)
print()
print(df.head())


df.rename(columns={'v1': 'Target', 'v2': 'Text'}, inplace=True)
print()
print(df.head())

encoder = LabelEncoder()
df['Target'] = encoder.fit_transform(df['Target'])
print()
print(df.head())

df.drop_duplicates(keep='first')

import matplotlib.pyplot as plt
plt.pie(df['Target'].value_counts(), 
        labels=['Ham', 'Spam'], 
        autopct="%0.2f%%",
        colors=['skyblue', 'orange'])

plt.legend()
plt.title("dataset distribution")
plt.axis('equal')
#plt.show()

import nltk
import seaborn
nltk.download('punkt_tab')


df['num_characters'] = df['Text'].apply(len)
print()
print(df.head())


df["Word_List"] = df['Text'].apply(lambda x: nltk.word_tokenize(x))
df["Word_Count"] = df['Word_List'].apply(len)
print()
print(df.head())

df["Sent_List"] = df['Text'].apply(lambda x: nltk.sent_tokenize(x))
df["Sent_Count"] = df['Sent_List'].apply(len)
print()
print(df.head())

sns.set_style(style='darkgrid')


fig,axes = plt.subplots(3,1,figsize=(12,4))
sns.histplot(data=df[df['Target']==0], x='num_characters', bins=30, color='green', label='Not Spam', kde=True, ax=axes[0])
sns.histplot(data=df[df['Target']==1], x='num_characters', bins=30, color='red', label='Spam', kde=True, ax=axes[0])
axes[0].set_title("Character Distribution ")
axes[0].set_xlabel("Number of Characters ")
axes[0].set_ylabel("Frequency ")
axes[0].legend()

sns.histplot(data=df[df['Target']==0], x='num_characters', bins=30, color='black', label='Not Spam', kde=True, ax=axes[1])
sns.histplot(data=df[df['Target']==1], x='num_characters', bins=30, color='orange', label='Spam', kde=True, ax=axes[1])
axes[1].set_title("Word Distribution ")
axes[1].set_xlabel("Number of Word ")
axes[1].set_ylabel("Frequency ")
axes[1].legend()

sns.histplot(data=df[df['Target']==0], x='num_characters', bins=30, color='blue', label='Not Spam', kde=True, ax=axes[2])
sns.histplot(data=df[df['Target']==1], x='num_characters', bins=30, color='yellow', label='Spam', kde=True, ax=axes[2])
axes[2].set_title("Sentence Distribution ")
axes[2].set_xlabel("Number of Sentence  ")
axes[2].set_ylabel("Frequency")
axes[2].legend()

plt.tight_layout()
#plt.show()

sns.pairplot(df, hue='Target')
#plt.show()



numeric_df=df[['Target','num_characters','Word_Count','Sent_Count']]
plt.figure(figsize=(7,5))
sns.heatmap(numeric_df.corr(), annot=True, cmap='PiYG')
plt.title("Correlation heatmap")
#plt.show()

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
nltk.download('stopwords')
def transform_text(text):
        text = text.lower()
        text = nltk.word_tokenize(text)
        y = []
        for i in text:
                if i.isalnum():
                        y.append(i)         
                    
        text = y[:]
        y.clear()
        for i in text:
                if i not in nltk.corpus.stopwords.words('english'):
                        y.append(i) 
        ps = PorterStemmer()
        text = y[:]     
        y.clear()
        for i in text:
                y.append(ps.stem(i))
                
        return " ".join(y)
           
                    
                    
#print(stopwords.words('english'))
#import string
#print()
#print(string.punctuation)   

#result = transfrom_text("Thomas Loves Driving a Car ! & Marry Loves Eating a Pizza ")
#print(result)


df["Transformed_Text"] = df["Text"].apply(transform_text)
print(df.head())        

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import train_test_split
cv = CountVectorizer()
X = cv.fit_transform(df['Transformed_Text']).toarray()
y = df['Target'].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

gnb = GaussianNB()
mnb = MultinomialNB()
bnb = BernoulliNB()     

for model,name in zip([gnb, mnb, bnb], ['GaussianNB', 'MultinomialNB', 'BernoulliNB']):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        print(f"{name}")
        print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
        print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
        print(f"Precision: {precision_score(y_test, y_pred)}")
        

tfidf =  TfidfVectorizer()
X = tfidf.fit_transform(df['Transformed_Text']).toarray()
y = df['Target'].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier , AdaBoostClassifier ,ExtraTreesClassifier
from sklearn.ensemble import GradientBoostingClassifier ,StackingClassifier

models = {
        "GaussianNB": GaussianNB(),
        "MultinomialNB": MultinomialNB(),
        "BernoulliNB": BernoulliNB(),
        "Logistic Regression": LogisticRegression(),
        "SVC": SVC(),
        "Desicion Tree Classifier": DecisionTreeClassifier(),
        "KNeighbors Classifier": KNeighborsClassifier(),
        "Random Forest Classifier": RandomForestClassifier(),
        "AdaBoost Classifier": AdaBoostClassifier(),
        "Extra Trees Classifier": ExtraTreesClassifier(),
        "Gradient Boosting Classifier": GradientBoostingClassifier()
}

Performance_data = []
for name, model in models.items():
        print()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        print(f"{name}")
        print(f"Confusion Matrix: {confusion_matrix(y_test, y_pred)}")
        print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
        print(f"Precision: {precision_score(y_test, y_pred)}")
        
        
log_reg = LogisticRegression(solver='liblinear', max_iter=1000)
log_reg.fit(X_train, y_train)
y_pred_lr= log_reg.predict(X_test)
print("Logistic Regression")
print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred_lr)}")
print(f"Accuracy: {accuracy_score(y_test, y_pred_lr)}")
print(f"Precision: {precision_score(y_test, y_pred_lr)}")
        
        
from sklearn.model_selection import GridSearchCV
param_grid_lr = {
        'C': [0.01, 0.1, 1, 10,],
        'solver': ['liblinear', 'lbfgs'],
        'penalty': ['l1', 'l2']
}
print()
grid_lr = GridSearchCV(LogisticRegression(), param_grid_lr, cv=5,scoring='precision')
grid_lr.fit(X_train, y_train)
best_lr = grid_lr.best_estimator_
y_pred_best_lr = best_lr.predict(X_test)
print()
print("Logistic Regression after Hyperparameter Tuning")
print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred_best_lr)}")
print(f"Accuracy: {accuracy_score(y_test, y_pred_best_lr)}")
print(f"Precision: {precision_score(y_test, y_pred_best_lr)}")

import os
import pickle

stack = StackingClassifier(
        estimators=[('mnb',MultinomialNB(alpha=0.2)),
                 ('lr',best_lr),
                 ('rf',RandomForestClassifier(n_estimators=200)),],
        final_estimator=LogisticRegression(class_weight='balanced'),
        cv=5,
        n_jobs=-1)
stack.fit(X_train, y_train)

os.makedirs('models', exist_ok=True)
pickle.dump(tfidf,open('models/vectorizer.pkl','wb'))
pickle.dump(stack,open('models/model.pkl','wb'))

print()
print(f"Model Installed Successfully")
