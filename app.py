import streamlit as st
import numpy as np
import joblib

# load model files
model = joblib.load("genre_model.pkl")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("label_encoder.pkl")

st.set_page_config(page_title="Music Genre Predictor", page_icon="🎵")

st.title("🎵 Spotify Music Genre Classifier")
st.write("Enter song audio features to predict its genre")

st.sidebar.header("Audio Features")

# Input fields
danceability = st.sidebar.slider("Danceability", 0.0, 1.0, 0.5)
energy = st.sidebar.slider("Energy", 0.0, 1.0, 0.5)
loudness = st.sidebar.slider("Loudness", -60.0, 0.0, -5.0)
explicit = st.sidebar.selectbox("Explicit", [0,1])
speechiness = st.sidebar.slider("Speechiness", 0.0, 1.0, 0.05)
acousticness = st.sidebar.slider("Acousticness", 0.0, 1.0, 0.3)
instrumentalness = st.sidebar.slider("Instrumentalness", 0.0, 1.0, 0.0)
liveness = st.sidebar.slider("Liveness", 0.0, 1.0, 0.1)
valence = st.sidebar.slider("Valence", 0.0, 1.0, 0.5)
tempo = st.sidebar.slider("Tempo", 50.0, 200.0, 120.0)
duration_ms = st.sidebar.slider("Duration (ms)", 50000, 400000, 200000)

# feature order must match training
features = np.array([[danceability, energy, loudness, explicit,
                      speechiness, acousticness, instrumentalness,
                      liveness, valence, tempo, duration_ms]])

# prediction
if st.button("Predict Genre 🎧"):
    scaled = scaler.transform(features)
    pred = model.predict(scaled)
    genre = encoder.inverse_transform(pred)[0]

    st.success(f"Predicted Genre: **{genre}**")

    # probability chart
    probs = model.predict_proba(scaled)[0]
    st.subheader("Confidence Levels")
    st.bar_chart(probs)
