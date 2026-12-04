# Step 2: the Flask web app
from flask import Flask, render_template, request
import joblib, pandas as pd

app = Flask(__name__)                 # create the app
model = joblib.load("model.pkl")      # load the trained model once

FEATURES = ["Pregnancies","Glucose","BloodPressure","SkinThickness",
            "Insulin","BMI","DPF","Age"]

@app.route("/", methods=["GET", "POST"])     # the home page URL
def home():
    result = prob = None
    if request.method == "POST":             # the form was submitted
        values = [float(request.form[f]) for f in FEATURES]
        X = pd.DataFrame([values], columns=FEATURES)
        prob = round(model.predict_proba(X)[0][1] * 100, 1)
        result = "Diabetic" if prob >= 50 else "Not diabetic"
    return render_template("index.html", features=FEATURES,
                           result=result, prob=prob)

if __name__ == "__main__":
    app.run(debug=True)               # open http://127.0.0.1:5000
