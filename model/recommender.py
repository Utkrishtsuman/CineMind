# model/recommender.py
import sqlite3
import pandas as pd
import numpy as np
import pickle
import os

from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
from surprise import accuracy

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "cinemind.db")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "svd_model.pkl")

def load_ratings_from_db(limit=None):
    """
    Load ratings from local SQLite DB into pandas DataFrame.
    If limit is given, loads first `limit` rows (useful for quick tests).
    """
    conn = sqlite3.connect(DB_PATH)
    query = "SELECT userId, movieId, rating FROM ratings"
    if limit:
        query += f" LIMIT {limit}"
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df

def train_save_model(n_factors=100, n_epochs=20, sample_frac=None, test_size=0.2, random_state=42, limit=None):
    """
    Train an SVD model on the ratings in the local DB and save it to disk.

    - sample_frac: float between 0 and 1 to randomly sample fraction of ratings (useful to speed up).
    - limit: integer to limit number of rows read from DB (alternative quick test).
    """
    print("Loading ratings from DB...")
    df = load_ratings_from_db(limit=limit)
    if sample_frac:
        df = df.sample(frac=sample_frac, random_state=random_state).reset_index(drop=True)

    print(f"Ratings shape: {df.shape}")
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(df[['userId', 'movieId', 'rating']], reader)

    print("Splitting dataset...")
    trainset, testset = train_test_split(data, test_size=test_size, random_state=random_state)

    print(f"Training SVD: factors={n_factors}, epochs={n_epochs} ...")
    algo = SVD(n_factors=n_factors, n_epochs=n_epochs, verbose=True)
    algo.fit(trainset)

    print("Evaluating on testset...")
    preds = algo.test(testset)
    rmse = accuracy.rmse(preds, verbose=True)

    # Save model and metadata (we'll save the Surprise model object)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(algo, f)
    print(f"Model saved to {MODEL_PATH}")
    return algo, rmse

def load_model(path=None):
    """Load saved Surprise model and reattach trainset if missing."""
    p = path or MODEL_PATH
    if not os.path.exists(p):
        raise FileNotFoundError(f"Model file not found at {p}. Train first with train_save_model().")
    with open(p, "rb") as f:
        algo = pickle.load(f)

    # Reattach trainset if missing
    if not hasattr(algo, "trainset") or algo.trainset is None:
        print("🔄 Reattaching trainset to model...")
        df = load_ratings_from_db(limit=100000)  # adjust limit for performance
        reader = Reader(rating_scale=(0.5, 5.0))
        data = Dataset.load_from_df(df[['userId', 'movieId', 'rating']], reader)
        trainset = data.build_full_trainset()
        algo.trainset = trainset
    return algo


def get_all_movies_df():
    """Return movies dataframe from DB: movieId, title, genres"""
    conn = sqlite3.connect(DB_PATH)
    movies = pd.read_sql_query("SELECT movieId, title, genres FROM movies", conn)
    conn.close()
    return movies

def get_user_rated_movies(user_id):
    """Return list of movieIds user has rated (from DB)."""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(f"SELECT movieId FROM ratings WHERE userId = {int(user_id)}", conn)
    conn.close()
    return df['movieId'].tolist()

def recommend_fast(algo, user_id, top_n=20):
    """
    Fast recommendation using internal SVD matrices.
    Handles both known and cold-start users.
    """
    from surprise import Dataset, Reader
    import pandas as pd
    import sqlite3
    import numpy as np

    movies = get_all_movies_df()
    trainset = algo.trainset

    # --- check if user exists ---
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
        global_mean = trainset.global_mean

        user_vec = pu[uid_inner]
        est_offsets = np.dot(qi, user_vec)
        ests_inner = global_mean + bu[uid_inner] + bi + est_offsets

        raw_ids = [int(trainset.to_raw_iid(i)) for i in range(trainset.n_items)]
        ests = pd.DataFrame({"movieId": raw_ids, "est_rating": ests_inner})
        rated = set(get_user_rated_movies(user_id))
        candidates = ests[~ests['movieId'].isin(rated)]
        candidates = candidates.merge(movies, on="movieId", how="left")
        top = candidates.sort_values("est_rating", ascending=False).head(top_n)
        return list(top[['movieId', 'title', 'est_rating']].itertuples(index=False, name=None))

    else:
        # --- cold-start fallback: top globally-rated movies ---
        conn = sqlite3.connect(DB_PATH)
        query = """
            SELECT r.movieId, m.title, AVG(r.rating) as avg_rating, COUNT(r.rating) as cnt
            FROM ratings r
            JOIN movies m ON r.movieId = m.movieId
            GROUP BY r.movieId
            HAVING cnt >= 20
            ORDER BY avg_rating DESC, cnt DESC
            LIMIT ?
        """
        top_popular = pd.read_sql_query(query, conn, params=(top_n,))
        conn.close()
        return list(top_popular[['movieId', 'title', 'avg_rating']].itertuples(index=False, name=None))


if __name__ == "__main__":
    # Quick CLI for training and testing (small helpers)
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Train and save SVD model")
    parser.add_argument("--sample_frac", type=float, default=None, help="Sample fraction of ratings for faster training")
    parser.add_argument("--limit", type=int, default=None, help="Limit rows loaded from DB (for quick tests)")
    parser.add_argument("--user", type=int, default=None, help="User id to test recommendations for")
    parser.add_argument("--topn", type=int, default=10, help="Number of recommendations to show")
    args = parser.parse_args()

    if args.train:
        algo, rmse = train_save_model(sample_frac=args.sample_frac, limit=args.limit)
        print("RMSE on test sample:", rmse)
    else:
        algo = load_model()

    if args.user is not None:
        recs = recommend_fast(algo, args.user, top_n=args.topn)
        print(f"Top {args.topn} recommendations for user {args.user}:")
        for r in recs:
            print(r)
