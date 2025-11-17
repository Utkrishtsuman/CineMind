import sqlite3

def create_connection():
    conn = sqlite3.connect("cinemind.db")  # Local offline DB
    return conn

def create_tables():
    conn = create_connection()
    cursor = conn.cursor()

    # --- MOVIES TABLE ---
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS movies (
        movieId INTEGER PRIMARY KEY,
        title TEXT,
        genres TEXT
    )
    """)

    # --- RATINGS TABLE ---
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS ratings (
        userId INTEGER,
        movieId INTEGER,
        rating REAL,
        timestamp INTEGER,
        FOREIGN KEY(movieId) REFERENCES movies(movieId)
    )
    """)

    # --- TAGS TABLE ---
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS tags (
        userId INTEGER,
        movieId INTEGER,
        tag TEXT,
        timestamp INTEGER,
        FOREIGN KEY(movieId) REFERENCES movies(movieId)
    )
    """)

    # --- LINKS TABLE ---
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS links (
        movieId INTEGER PRIMARY KEY,
        imdbId TEXT,
        tmdbId TEXT,
        FOREIGN KEY(movieId) REFERENCES movies(movieId)
    )
    """)

    conn.commit()
    conn.close()
    print("✅ Database and tables created successfully (MovieLens schema).")

if __name__ == "__main__":
    create_tables()
