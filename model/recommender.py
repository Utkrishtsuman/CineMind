import sqlite3
import pandas as pd
import numpy as np
import pickle
import os
from surprise import Dataset, Reader

DB_PATH = "cinemind.db"
MODEL_PATH = "model/svd_model.pkl"



def load_ratings_from_db(limit=None):
    conn = sqlite3.connect(DB_PATH)
    query = "SELECT userId, movieId, rating FROM ratings"
    if limit:
        query += f" LIMIT {limit}"
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df



def load_model(path=MODEL_PATH):
    with open(path, "rb") as f:
        algo = pickle.load(f)

    # Reattach trainset if missing
    if not hasattr(algo, "trainset") or algo.trainset is None:
        print("Reattaching trainset...")
        df = load_ratings_from_db(limit=200000)
        reader = Reader(rating_scale=(0.5, 5.0))
        data = Dataset.load_from_df(df[['userId', 'movieId', 'rating']], reader)
        trainset = data.build_full_trainset()
        algo.trainset = trainset

    return algo



def get_all_movies_df():
    conn = sqlite3.connect(DB_PATH)
    movies = pd.read_sql_query("SELECT movieId, title, genres FROM movies", conn)
    conn.close()
    return movies



def get_user_rated_movies(user_id):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        f"SELECT movieId FROM ratings WHERE userId = {user_id}", conn)
    conn.close()
    return df['movieId'].tolist()



def recommend_fast(algo, user_id, top_n=15):
    movies = get_all_movies_df()
    trainset = algo.trainset

    # Check user existence
    try:
        uid_inner = trainset.to_inner_uid(str(user_id))
        user_exists = True
    except ValueError:
        user_exists = False


    if user_exists:
        pu = algo.pu
        qi = algo.qi
        bu = algo.bu
        bi = algo.bi
        mean = trainset.global_mean

        user_vec = pu[uid_inner]
        preds_inner = mean + bu[uid_inner] + bi + np.dot(qi, user_vec)

        raw_ids = [int(trainset.to_raw_iid(i)) for i in range(trainset.n_items)]

        df = pd.DataFrame({
            "movieId": raw_ids,
            "score": preds_inner
        })

        rated = set(get_user_rated_movies(user_id))
        df = df[~df["movieId"].isin(rated)]

        df = df.merge(movies, on="movieId", how="left")
        df = df.sort_values("score", ascending=False).head(top_n)

        return list(df[["movieId", "title", "genres", "score"]].itertuples(index=False, name=None))


    conn = sqlite3.connect(DB_PATH)
    query = """
        SELECT r.movieId, m.title, m.genres, AVG(r.rating) AS avg_rating, COUNT(*) AS cnt
        FROM ratings r
        JOIN movies m ON r.movieId = m.movieId
        GROUP BY r.movieId
        HAVING cnt >= 20
        ORDER BY avg_rating DESC, cnt DESC
        LIMIT ?
    """
    top = pd.read_sql_query(query, conn, params=(top_n,))
    conn.close()

    return list(top[["movieId", "title", "genres", "avg_rating"]].itertuples(index=False, name=None))
