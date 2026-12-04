# Step 1: train the model once and save it to a file
import pandas as pd, numpy as np, joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

cols = ["Pregnancies","Glucose","BloodPressure","SkinThickness",
        "Insulin","BMI","DPF","Age","Outcome"]
df = pd.read_csv("pima-indians-diabetes.csv", header=None, names=cols)

# zeros in these columns mean "missing" -> replace with the median
for c in ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]:
    df[c] = df[c].replace(0, np.nan).fillna(df[c].median())

X, y = df.drop(columns="Outcome"), df["Outcome"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                          stratify=y, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_tr, y_tr)
print("Test accuracy:", round(accuracy_score(y_te, model.predict(X_te)), 3))
joblib.dump(model, "model.pkl")
print("Saved model.pkl")
