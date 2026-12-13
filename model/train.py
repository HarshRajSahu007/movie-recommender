import ast
import json
import pandas as pd
import re
from pathlib import Path

from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path("C:/Users/harsh/OneDrive/Desktop/movies_recom/data")
OUTPUT_DIR = Path("C:/Users/harsh/OneDrive/Desktop/movies_recom/backend/artifacts")

def parse_list(text):
    if not isinstance(text, str):
        return []
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return ast.literal_eval(text)

def names(text, limit=None):
    found = [item["name"] for item in parse_list(text)]
    return found[:limit] if limit is not None else found


def director(text):
    return [person["name"] for person in parse_list(text) if person.get("job") == "Director"]

def squash(words):
    return [re.sub(r"\W+", "", word) for word in words]

def build_tag(row):
    parts = [row["overview"]]
    parts += squash(names(row["genres"]))
    parts += squash(names(row["keywords"]))
    parts += squash(names(row["cast"], limit=3))
    parts += squash(director(row["crew"]))
    return " ".join(parts)

def recommend(title, movies,vectors, k=5):
    i= movies.index[movies["title"] == title][0]
    scores = cosine_similarity(vectors[[i]], vectors).ravel()
    scores[i] = -1  # Exclude the movie itself from recommendations
    best = scores.argsort()[::-1][:k]
    return movies["title"].iloc[best].tolist()

def main():
    movies = pd.read_csv(DATA_DIR / "tmdb_5000_movies.csv")
    credits = pd.read_csv(DATA_DIR / "tmdb_5000_credits.csv")
    df = movies.merge(credits.drop(columns=["title"]), left_on="id", right_on="movie_id")
    df = df[["movie_id", "title","release_date", "overview", "genres", "keywords", "cast", "crew"]]
    df = df.dropna(subset=["overview"]).reset_index(drop=True)
    print(f"Loaded {len(df)} movies")

    df["tag"] = df.apply(build_tag, axis=1)
    df["year"] = pd.to_numeric(df["release_date"].str[:4], errors="coerce").fillna(0).astype(int)

    print("\nExample tags: ", df.loc[0,"title"],"->", df.loc[0,"tag"][:200],"...")

    vectorizer = TfidfVectorizer(stop_words="english",min_df=2)
    vectors = sparse.csr_matrix(vectorizer.fit_transform(df["tag"]), dtype="float32")
    print(f"Vectorized {len(df)} movies into {vectors.shape[1]} features")

    titles = set(df["title"])
    for title in ["Avatar", "The Dark Knight Rises", "Toy Story"]:
        if title in titles:
            print(f"\nBecause you liked {title}:")
            for rec in recommend(title, df, vectors):
                print("  -", rec)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df[["movie_id","title","year"]].to_csv(OUTPUT_DIR / "movies.csv", index=False)
    sparse.save_npz(OUTPUT_DIR / "vectors.npz", vectors)
    print(f"Saved processed movies to {OUTPUT_DIR / 'movies.csv'}")
    print(f"Saved vectors to {OUTPUT_DIR / 'vectors.npz'}")

if __name__ == "__main__":
    main()
