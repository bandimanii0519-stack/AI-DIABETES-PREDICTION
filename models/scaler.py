import joblib as jb

from sklearn.preprocessing import StandardScaler


sc=StandardScaler()


jb.dump(sc, "models/scaler.pkl")

print("Scaler saved successfully!")