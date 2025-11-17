import pandas as pd
import sqlite3

# Connect to DB
conn = sqlite3.connect("cinemind.db")

# Load MovieLens CSVs
movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")
tags = pd.read_csv("data/tags.csv")
links = pd.read_csv("data/links.csv")

# Save into SQLite
movies.to_sql("movies", conn, if_exists="append", index=False)
ratings.to_sql("ratings", conn, if_exists="append", index=False)
tags.to_sql("tags", conn, if_exists="append", index=False)
links.to_sql("links", conn, if_exists="append", index=False)

conn.close()
print("All MovieLens data inserted into local SQLite database successfully!")
