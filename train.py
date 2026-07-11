
import pandas as pd
import joblib as jb

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier


dF = pd.read_csv(r"C:\Users\Bandi Mani\Downloads\archive\diabetes.csv")

X = dF.drop("Outcome", axis=1)
y = dF["Outcome"]


X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=42, stratify=y)


scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)


jb.dump(model, "models/diabetes_model.pkl")
jb.dump(scaler, "models/scaler.pkl")

