import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import train_test_split

dF=pd.read_csv(r"C:\Users\Bandi Mani\Downloads\archive\diabetes.csv")

X=dF.drop('Outcome',axis=1)
y=dF['Outcome']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=1/3,random_state=42,stratify=y)

sc=StandardScaler()

X_train=sc.fit_transform(X_train)
X_test=sc.transform(X_test)

model = RandomForestClassifier(random_state=42)

model.fit(X_train, y_train)

import joblib as jb

jb.dump(model, "models/diabetes_model.pkl")