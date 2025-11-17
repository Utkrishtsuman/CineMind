from flask import Flask, render_template, request
from model.recommender import load_model, recommend_fast
import os

app = Flask(__name__)

# Load the trained model once
MODEL_PATH = os.path.join("model", "svd_model.pkl")
algo = load_model(MODEL_PATH)

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/recommend", methods=["POST"])
def recommend():
    try:
        user_id = int(request.form["user_id"])
        top_n = int(request.form.get("top_n", 10))
        recs = recommend_fast(algo, user_id, top_n=top_n)
        return render_template("recommend.html", user_id=user_id, movies=recs)
    except Exception as e:
        return f"<h3>Error: {e}</h3>"

if __name__ == "__main__":
    app.run(debug=True)
