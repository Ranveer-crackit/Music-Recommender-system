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
NEIGHBOR_COUNT = 35

def transform_plays_to_ratings(df, alpha=1.0, epsilon=1.0):
    """
    Transforms raw play counts into a 'Confidence Rating'
    using the Hu et al. (2008) Logarithmic formula.

    Formula: r = 1 + alpha * log(1 + plays / epsilon)
    """
    df['rating'] = 1 + alpha * np.log(1 + (df['plays'] / epsilon))

    print(f"--- Data Transformation (alpha={alpha}, epsilon={epsilon}) ---")
    print(f"Min Rating: {df['rating'].min():.2f}")
    print(f"Max Rating: {df['rating'].max():.2f}")
    print(f"Mean Rating: {df['rating'].mean():.2f}")
    return df

def predict_user_rating(user_idx, song_idx, R, user_similarity, user_means):
    """Predicts rating for a specific User-Song pair using Neighbors"""

    # 1. Get the User's neighbors
    if user_idx >= len(user_similarity): return user_means[user_idx]  # Fallback

    sim_scores = user_similarity[user_idx]
    # Top N neighbors (excluding self)
    neighbor_indices = sim_scores.argsort()[::-1][1:NEIGHBOR_COUNT + 1]

    numerator = 0
    denominator = 0

    for n_idx in neighbor_indices:
        sim = sim_scores[n_idx]

        # Check if neighbor rated this song
        if R[n_idx, song_idx] > 0:
            neighbor_mean = user_means[n_idx][0]
            neighbor_rating = R[n_idx, song_idx]
#             The neighbor gave this song a 5.0." (neighbor_rating)
#
# "The neighbor usually gives a 4.2." (neighbor_mean)
#
# "Therefore, they liked this song +0.8 more than usual."
            # Weighted Deviation
            numerator += sim * (neighbor_rating - neighbor_mean)
            denominator += sim

    if denominator > 0:
        # Add back the target user's mean
        prediction = user_means[user_idx][0] + (numerator / denominator)

        # Clip prediction to range (0 to ~7 usually for log data)
        return max(0, prediction)

    else:
        # If no neighbors rated this song, return User's Average (Baseline)
        return user_means[user_idx][0]


def main():
    print("--- Step 1: Loading Data ---")
    df = pd.read_csv(TRIPLETS_FILE)

    # Log Transform (Implicit -> Explicit proxy)
    # We assume 'plays' or 'play_count' exists
    # plays_col = 'plays' if 'plays' in df.columns else 'play_count'
    # df['rating'] = np.log1p(df[plays_col])
    # Add the function definition at the top
    # Then call it in your main()
    df = transform_plays_to_ratings(df, alpha=2.0, epsilon=1.0)

    print(f"Loaded {len(df)} rows.")

    # --- STEP 2: TRAIN / TEST SPLIT ---
    print("\n--- Step 2: Splitting Data (80% Train / 20% Test) ---")
    # We split the INTERACTIONS, not the users.
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    print(f"Training on {len(train_df)} rows.")
    print(f"Testing on {len(test_df)} rows.")

    # --- STEP 3: TRAINING (Build Matrix on TRAIN DATA ONLY) ---
    print("\n--- Step 3: Building Model on Training Data ---")

    # Pivot the TRAIN data
    user_item_matrix = train_df.pivot(index='user', columns='song', values='rating').fillna(0)

    R = user_item_matrix.values
    users = list(user_item_matrix.index)
    songs = list(user_item_matrix.columns)

    # Create Mappers for fast lookup
    user_map = {u: i for i, u in enumerate(users)}
    song_map = {s: i for i, s in enumerate(songs)}

    print("Calculating Pearson Similarity (Train)...")
    # Mean Centering
    user_means = np.true_divide(R.sum(1), (R != 0).sum(1)).reshape(-1, 1)
    user_means[np.isnan(user_means)] = 0
    R_centered = R - user_means

    # Similarity Matrix
    user_similarity = cosine_similarity(R_centered)
    user_similarity[user_similarity < 0] = 0

    # --- STEP 4: EVALUATION (Predicting the Test Set) ---
    print("\n--- Step 4: Evaluating on Test Set... ---")
    print("(This loop might take a moment depending on test size)")

    y_true = []
    y_pred = []

    # Optimization: Only evaluate a subset if Test > 10,000 rows to save time
    test_subset = test_df.head(5000)

    counter = 0
    total = len(test_subset)

    for index, row in test_subset.iterrows():
        user_id = row['user'] if 'user' in row else row['user_id']
        song_id = row['song'] if 'song' in row else row['song_id']
        actual_rating = row['rating']

        # Check if User/Song exist in Training Data (Cold Start Check)
        if user_id in user_map and song_id in song_map:
            u_idx = user_map[user_id]
            s_idx = song_map[song_id]

            # Predict
            prediction = predict_user_rating(u_idx, s_idx, R, user_similarity, user_means)

            y_true.append(actual_rating)
            y_pred.append(prediction)

        counter += 1
        if counter % 1000 == 0:
            print(f"   Processed {counter}/{total} predictions...")

    # --- STEP 5: CALCULATE RMSE ---
    print("\n--- Step 5: Final Results ---")

    rmse = math.sqrt(mean_squared_error(y_true, y_pred))

    print(f"✅ RMSE Score: {rmse:.4f}")
    print("-" * 40)
    print("INTERPRETATION:")
    print(f"On average, the model's prediction is off by {rmse:.2f} points.")
    print("Since we used Log(Plays), a rating of 1.0 ~= 1.7 plays, and 4.0 ~= 54 plays.")
    print("Lower is better!")


if __name__ == '__main__':
    main()