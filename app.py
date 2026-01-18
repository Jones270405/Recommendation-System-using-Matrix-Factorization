import streamlit as st
import pandas as pd
import numpy as np

from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt


# APP TITLE
st.title("Movie Recommendation System")
st.write("Collaborative Filtering using Matrix Factorization (SVD)")

# LOAD DATA
@st.cache_data
def load_data():
    ratings = pd.read_csv("ratings.csv")
    movies = pd.read_csv("movies.csv")
    return ratings, movies

ratings, movies = load_data()

st.subheader("Ratings Preview")
st.dataframe(ratings.head())

# CREATE USER-ITEM MATRIX
user_ids = ratings['userId'].unique()
movie_ids = ratings['movieId'].unique()

user_to_index = {u: i for i, u in enumerate(user_ids)}
movie_to_index = {m: i for i, m in enumerate(movie_ids)}
index_to_movie = {i: m for m, i in movie_to_index.items()}

rows = ratings['userId'].map(user_to_index)
cols = ratings['movieId'].map(movie_to_index)
values = ratings['rating'].values

user_item_sparse = csr_matrix(
    (values, (rows, cols)),
    shape=(len(user_ids), len(movie_ids))
)

# MATRIX FACTORIZATION (SAFE)
@st.cache_resource
def train_model(_matrix):
    svd = TruncatedSVD(n_components=20, random_state=42)
    user_features = svd.fit_transform(_matrix)
    movie_features = svd.components_
    return user_features, movie_features

user_features, movie_features = train_model(user_item_sparse)

# RECOMMENDATION FUNCTION
def recommend_movies(user_id, top_n=5):
    if user_id not in user_to_index:
        return []

    user_idx = user_to_index[user_id]
    scores = np.dot(user_features[user_idx], movie_features)

    watched_movies = set(ratings[ratings['userId'] == user_id]['movieId'])

    recommendations = []
    for idx, movie_id in enumerate(movie_ids):
        if movie_id not in watched_movies:
            title = movies[movies['movieId'] == movie_id]['title'].values[0]
            recommendations.append((title, scores[idx]))

    recommendations.sort(key=lambda x: x[1], reverse=True)
    return recommendations[:top_n]

# USER INPUT
st.sidebar.header("Recommendation Settings")
user_id = st.sidebar.selectbox("Select User ID", user_ids)
top_n = st.sidebar.slider("Number of Recommendations", 1, 10, 5)

# SHOW RECOMMENDATIONS
st.subheader(f"Top {top_n} Movie Recommendations")

top_recs = recommend_movies(user_id, top_n)

if top_recs:
    rec_df = pd.DataFrame(top_recs, columns=["Movie Title", "Predicted Score"])
    st.dataframe(rec_df)

    fig, ax = plt.subplots()
    ax.barh(rec_df["Movie Title"], rec_df["Predicted Score"])
    ax.invert_yaxis()
    ax.set_xlabel("Predicted Preference Score")
    ax.set_title("Recommended Movies")
    st.pyplot(fig)
else:
    st.warning("No recommendations found.")

# EVALUATION METRICS (SAMPLED)
@st.cache_data
def evaluate_model(sample_size=5000):
    sample = ratings.sample(sample_size, random_state=42)

    actual, predicted = [], []

    for _, row in sample.iterrows():
        u = user_to_index[row['userId']]
        m = movie_to_index[row['movieId']]
        pred = np.dot(user_features[u], movie_features[:, m])
        actual.append(row['rating'])
        predicted.append(pred)

    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    return rmse, mae

rmse, mae = evaluate_model()

st.subheader("Evaluation Metrics")
st.write(f"RMSE: **{rmse:.3f}**")
st.write(f"MAE: **{mae:.3f}**")
