"""
Step 4 - Frontend: a Streamlit page that talks to the FastAPI backend.

Run it locally from the project root, with the backend already running:
    streamlit run frontend/app.py
"""

import os

import requests
import streamlit as st

# Where the backend lives. On your laptop this is localhost. On Streamlit Community Cloud,
# add BACKEND_URL in the app's Secrets; Streamlit turns root-level secrets into environment variables.
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = 90  # seconds. A sleeping free Render backend takes about a minute to wake up.

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")
st.title("🎬 Movie Recommender")
st.write("Pick a movie you like and get similar ones.")


@st.cache_data(ttl=3600, show_spinner="Loading movies (the first load can take a minute)...")
def load_movies():
    response = requests.get(f"{BACKEND_URL}/movies", timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def label(movie):
    """'Avatar (2009)', so two movies with the same title stay apart."""
    return f"{movie['title']} ({movie['year']})" if movie["year"] else movie["title"]


try:
    movies = load_movies()
except requests.RequestException:
    st.error(f"Can't reach the backend at {BACKEND_URL}. Is it running?")
    st.stop()

label_to_id = {label(m): m["movie_id"] for m in movies}
choice = st.selectbox("Movie you like", list(label_to_id))
how_many = st.slider("How many recommendations", min_value=3, max_value=10, value=5)

if st.button("Recommend", type="primary"):
    with st.spinner("Finding similar movies..."):
        try:
            response = requests.get(
                f"{BACKEND_URL}/recommend/{label_to_id[choice]}",
                params={"k": how_many},
                timeout=TIMEOUT,
            )
            response.raise_for_status()
        except requests.RequestException as error:
            st.error(f"The backend didn't answer: {error}")
            st.stop()

    recommendations = response.json()["recommendations"]
    columns = st.columns(5)
    for n, rec in enumerate(recommendations):
        with columns[n % 5]:  # 5 per row
            if rec["poster_url"]:
                st.image(rec["poster_url"])
            st.markdown(f"**{label(rec)}**")

st.caption("This product uses the TMDB API but is not endorsed or certified by TMDB.")