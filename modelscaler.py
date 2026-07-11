import joblib 

from sklearn.preprocessing import StandardScaler


sc=StandardScaler()


joblib.dump(sc, "scaler.pkl")

print("Scaler saved successfully!")