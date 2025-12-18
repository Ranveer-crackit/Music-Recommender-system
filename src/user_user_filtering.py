import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
import time
import os

# --- CONFIGURATION ---
DATA_DIR = '../data'
TRIPLETS_FILE = os.path.join(DATA_DIR, 'clean_triplets.csv')
MAPPING_FILE = os.path.join(DATA_DIR, 'unique_tracks.txt')
MIN_COMMON_SONGS = 1  # Only consider neighbors who share at least X songs

def main():
    print("--- Step 1: Data Transformation ---")
    # Load the filtered dataset
    df = pd.read_csv(TRIPLETS_FILE)

    # 1.1: Log Transformation (Crucial for Play Counts)
    # This squashes huge numbers (500 plays) into reasonable ratings (0-7 range)
    df['rating'] = np.log1p(df['plays'])
    print(f"Loaded {len(df)} interactions.")
    print(df)

    # 1.2: Create the User-Item Matrix (Dense or Sparse)
    # We use Pivot here to easily handle the Mean calculation
    # Fill NaN with 0 because in implicit feedback, not listening = 0 rating
    print("Creating User-Item Matrix...")
    user_item_matrix = df.pivot(index='user', columns='song', values='rating').fillna(0)
    print(user_item_matrix)
    # Get lists of user and song names for later lookup
    users = user_item_matrix.index
    songs = user_item_matrix.columns
    print(user_item_matrix)
    # Convert to numpy array for speed
    R = user_item_matrix.values
    print("R")
    print(R)
    print(f"Matrix Shape: {R.shape} (Users x Songs)")

    print("\n--- Step 2: Calculate Pearson Similarity ---")
    start_time = time.time()

    # 2.1: Mean Centering (The "Pearson" Magic Step)
    # Calculate the average rating for each user (ignoring zeros if possible, but for implicit we usually include them)
    # Here we subtract the row mean from every rating
    user_means = R.mean(axis=1).reshape(-1, 1)
    print(user_means)
    R_centered = R - user_means
    print("R_centred")
    print(R_centered)
    print("Calculating Cosine Similarity on Centered Data (aka Pearson)...")
    # 2.2: Calculate Similarity
    # Calculating Cosine on centered data IS Pearson Correlation
    user_similarity = cosine_similarity(R_centered)
    print("user_similarity")
    print(user_similarity)
    # Zero out negative correlations (optional, but usually improves accuracy for recommendation)
    user_similarity[user_similarity < 0] = 0

    print(f"Similarity Matrix calculated in {time.time() - start_time:.2f} seconds.")

    # --- PREDICTION & RANKING ---
    print("\n--- Step 3 & 4: Recommendation Logic ---")

    # Pick a test user (e.g., the first one in the list)
    target_user_idx = 0
    target_user_id = users[target_user_idx]
    print(f"Generating recommendations for User: {target_user_id}")

    # 3.1: Get Neighbors (k-NN)
    # Get similarity scores for this user
    sim_scores = user_similarity[target_user_idx]

    # Sort and get Top 10 Neighbors (exclude self at index 0)
    # argsort returns indices of sorted array (low to high), so we reverse it
    neighbor_indices = sim_scores.argsort()[::-1][1:11]

    # 3.2: Calculate Predicted Ratings (The Weighted Formula)
    # Formula: Pred = Mean_u + (Sum(Sim * (Rating_v - Mean_v)) / Sum(Sim))

    pred_ratings = {}

    # We only look at songs the user has NOT listened to (Candidate Generation)
    user_seen_songs = set(np.where(R[target_user_idx] > 0)[0])
    all_songs_indices = set(range(len(songs)))
    candidate_songs = list(all_songs_indices - user_seen_songs)

    # Limit candidates for speed if dataset is huge
    candidate_songs = candidate_songs[:500]

    target_mean = user_means[target_user_idx][0]

    for song_idx in candidate_songs:
        numerator = 0
        denominator = 0

        for n_idx in neighbor_indices:
            sim = sim_scores[n_idx]

            # Only count neighbor if they actually rated this song
            neighbor_rating = R[n_idx, song_idx]

            if neighbor_rating > 0:
                neighbor_mean = user_means[n_idx][0]
                # Add the weighted deviation
                numerator += sim * (neighbor_rating - neighbor_mean)
                denominator += sim

        if denominator > 0:
            # Final Prediction Math
            predicted_score = target_mean + (numerator / denominator)
            pred_ratings[songs[song_idx]] = predicted_score

    # 3.3: Ranking
    # Sort by predicted score
    top_recommendations = sorted(pred_ratings.items(), key=lambda x: x[1], reverse=True)[:10]

    print("\n🎵 Top 10 Recommended Songs (Pearson Method):")
    for song, score in top_recommendations:
        print(f"  - Song: {song} | Predicted Rating: {score:.2f}")

if __name__ == '__main__':
    main()