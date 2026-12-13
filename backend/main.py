import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import requests
import json
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI,HTTPException
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

ARTIFACTS = Path("C:/Users/harsh/OneDrive/Desktop/movies_recom/backend/artifacts")

movies = pd.read_csv(ARTIFACTS / "movies.csv")
VECTORS_NPZ = sparse.load_npz(ARTIFACTS / "vectors.npz")
row_of = {int(movie_id): idx for idx, movie_id in enumerate(movies["movie_id"])}
TMDB_API_KEY = os.getenv("TMDB_API_KEY","").strip()

app = FastAPI(title="Movies Recommendation API")

poster_cache = {}

def poster_url(movie_id):
    if not TMDB_API_KEY:
        raise ValueError("TMDB_API_KEY is not set")
    if movie_id in poster_cache:
        return poster_cache[movie_id]
    headers, params = {}, {}
    if TMDB_API_KEY.startswith("eyj"):
        headers["Authorization"] = f"Bearer {TMDB_API_KEY}"
    else:
        params = {}
        params["api_key"] = TMDB_API_KEY
    try:
        response = requests.get(
            f"https://api.themoviedb.org/3/movie/{movie_id}",
            headers=headers, params=params, timeout=5,
        )
        response.raise_for_status()
    except requests.RequestException:
        return None  # not cached, so the next request tries again

    path = response.json().get("poster_path")
    url = f"https://image.tmdb.org/t/p/w500{path}" if path else None
    poster_cache[movie_id] = url
    return url

@app.get("/")
def health():
    """Quick Check the server is Up"""
    return {"status": "ok", "movies": len(movies)}

@app.get("/movies")
def list_movies():
    return movies.to_dict(orient="records")

@app.get("/recommend/{movie_id}")
def reccommend(movie_id: int, k: int=5):
    if movie_id not in row_of:
        raise HTTPException(status_code=404, detail="Movie not found")
    k = max(1,min(k,20))
    idx = row_of[movie_id]
    similarities = cosine_similarity(VECTORS_NPZ[[idx]], VECTORS_NPZ).ravel()
    similarities[idx] = -1  # exclude the movie itself from recommendations
    similar_indices = similarities.argsort()[::-1][:k]
    recommended_movies = movies.iloc[similar_indices]
    ids = [int(x) for x in recommended_movies["movie_id"]]
    with ThreadPoolExecutor(max_workers = k) as pool:
        posters = list(pool.map(poster_url, recommended_movies["movie_id"]))
    return {
        "movie": {"movie_id": movie_id, "title": str(movies.at[idx, "title"])},
        "recommendations": [
            {
                "movie_id": mid,
                "title": str(title),
                "year": int(year),
                "score": round(float(score), 3),
                "poster_url": poster,
            }
            for mid, title, year, score, poster in zip(ids, recommended_movies["title"], recommended_movies["year"], similarities[similar_indices], posters)
        ],
    }

