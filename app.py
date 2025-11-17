from flask import Flask, render_template, request
from model.recommender import load_model, recommend_fast
import sqlite3, time
import os

app = Flask(__name__)


algo = load_model()


@app.route("/")
def home():
    return render_template("home.html")



@app.route("/rate")
def rate_movies():
    conn = sqlite3.connect("cinemind.db")
    
    # Generate new user ID automatically
    result = conn.execute("SELECT MAX(userId) FROM ratings").fetchone()
    new_user_id = (result[0] + 1) if result[0] else 1

    # Get 10 random movies
    movies = conn.execute(
        "SELECT movieId, title FROM movies ORDER BY RANDOM() LIMIT 10"
    ).fetchall()

    conn.close()

    return render_template("rate.html",
                           movies=movies,
                           new_user_id=new_user_id)




@app.route("/submit_ratings", methods=["POST"])
def submit_ratings():
    user_id = int(request.form["user_id"])
    timestamp = int(time.time())

    # Collect ratings
    ratings = {}
    for key in request.form:
        if key.startswith("movie_"):
            movie_id = int(key.split("_")[1])
            rating = float(request.form[key])
            ratings[movie_id] = rating

    # Save ratings in SQLite
    conn = sqlite3.connect("cinemind.db")
    cursor = conn.cursor()

    for movie_id, rating in ratings.items():
        cursor.execute(
            "INSERT INTO ratings (userId, movieId, rating, timestamp) VALUES (?, ?, ?, ?)",
            (user_id, movie_id, rating, timestamp)
        )

    conn.commit()
    conn.close()

    # Get personalized recommendations
    recs = recommend_fast(algo, user_id, top_n=15)

    return render_template("onboard_recommend.html",
                           movies=recs,
                           user_id=user_id)



@app.route("/recommend", methods=["POST"])
def recommend():
    user_id = int(request.form["user_id"])
    top_n = int(request.form.get("top_n", 10))

    recs = recommend_fast(algo, user_id, top_n)

    return render_template("recommend.html",
                           movies=recs,
                           user_id=user_id)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
