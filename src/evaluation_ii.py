import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
import math
import os

# --- CONFIGURATION ---
DATA_DIR = '../data'
TRIPLETS_FILE = os.path.join(DATA_DIR, 'final_mapped_data.csv')
NEIGHBOR_COUNT = 30


def predict_item_based(user_idx, song_idx, R, item_similarity, item_means):
    """Predicts rating using Item-Item Similarity"""

    # We look at the Target Song (song_idx)
    # We find its similar "Neighbor Songs"
    if song_idx >= len(item_similarity): return 0

    sim_scores = item_similarity[song_idx]
    # Top neighbors for this song
    neighbor_indices = sim_scores.argsort()[::-1][1:NEIGHBOR_COUNT + 1]

    numerator = 0
    denominator = 0

    for n_idx in neighbor_indices:
        sim = sim_scores[n_idx]

        # Check if the USER rated this neighbor song
        # (We look at R[user_idx, neighbor_idx])
        if R[user_idx, n_idx] > 0:
            # Get the rating the user gave to the neighbor song
            user_rating_for_neighbor = R[user_idx, n_idx]

            # Item-Based logic usually doesn't subtract User Mean
            # It weighs the raw rating (or item-mean centered rating)
            numerator += sim * user_rating_for_neighbor
            denominator += sim

    if denominator > 0:
        return numerator / denominator
    else:
        return 0


def main():
    print("--- Step 1: Loading Data ---")
    df = pd.read_csv(TRIPLETS_FILE)

    # Log Transform
    col_plays = 'plays' if 'plays' in df.columns else 'play_count'
    df['rating'] = np.log1p(df[col_plays])

    print(f"Loaded {len(df)} rows.")

    # --- STEP 2: TRAIN / TEST SPLIT ---
    print("\n--- Step 2: Splitting Data (80/20) ---")
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    # --- STEP 3: TRAINING ---
    print("\n--- Step 3: Building Item-Item Model ---")

    user_col = 'user' if 'user' in df.columns else 'user_id'
    song_col = 'song' if 'song' in df.columns else 'song_id'

    # Create Matrix
    # We need a fixed set of users/songs to ensure shapes match
    # We use the FULL dataset unique IDs to map, but fill with TRAIN values
    unique_users = df[user_col].unique()
    unique_songs = df[song_col].unique()

    user_map = {u: i for i, u in enumerate(unique_users)}
    song_map = {s: i for i, s in enumerate(unique_songs)}

    # Build Train Matrix manually to ensure dimensions match full dataset
    # (This prevents index errors if test set has a song not in train)
    print("Creating sparse matrix structure...")

    train_users = [user_map[u] for u in train_df[user_col]]
    train_songs = [song_map[s] for s in train_df[song_col]]
    train_ratings = train_df['rating'].values

    # Use dense matrix for similarity calc (be careful with RAM)
    # If 10k users, this is fine.
    R = np.zeros((len(unique_users), len(unique_songs)))
    R[train_users, train_songs] = train_ratings

    print(f"Matrix Shape: {R.shape}")

    # ITEM-BASED: Transpose to get Songs as Rows
    R_item = R.T

    print("Calculating Item-Item Similarity...")
    # Centering Item Means (Optional but good for Pearson consistency)
    item_means = np.true_divide(R_item.sum(1), (R_item != 0).sum(1)).reshape(-1, 1)
    item_means[np.isnan(item_means)] = 0
    R_item_centered = R_item - item_means

    item_similarity = cosine_similarity(R_item_centered)
    item_similarity[item_similarity < 0] = 0

    print("Similarity Calculated.")

    # --- STEP 4: EVALUATION ---
    print("\n--- Step 4: Evaluating on Test Set ---")

    y_true = []
    y_pred = []

    test_subset = test_df.head(5000)  # Optimization
    counter = 0

    for index, row in test_subset.iterrows():
        u_id = row[user_col]
        s_id = row[song_col]
        actual = row['rating']

        if u_id in user_map and s_id in song_map:
            u_idx = user_map[u_id]
            s_idx = song_map[s_id]

            prediction = predict_item_based(u_idx, s_idx, R, item_similarity, item_means)

            y_true.append(actual)
            y_pred.append(prediction)

        counter += 1
        if counter % 1000 == 0:
            print(f"   Evaluated {counter}...")

    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    print(f"\n✅ Item-Item RMSE Score: {rmse:.4f}")


if __name__ == '__main__':
    main()