import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import time
import os

# --- CONFIGURATION ---
DATA_DIR = '../data'
TRIPLETS_FILE = os.path.join(DATA_DIR, 'final_mapped_data.csv')
NEIGHBOR_COUNT = 10  # Look at top 10 similar songs


def main():
    print("--- Step 1: Loading Data ---")
    df = pd.read_csv(TRIPLETS_FILE)

    # Detect columns
    user_col = 'user' if 'user' in df.columns else 'user_id'
    song_col = 'song' if 'song' in df.columns else 'song_id'
    plays_col = 'plays' if 'plays' in df.columns else 'play_count'

    # Create Lookup Dictionary (Song ID -> Title)
    print("Creating Song Name Dictionary...")
    temp_df = df[[song_col, 'title', 'artist']].drop_duplicates(subset=song_col)
    song_lookup = temp_df.set_index(song_col).apply(
        lambda row: f"{row['title']} - {row['artist']}", axis=1
    ).to_dict()

    # Log Transform
    df['rating'] = np.log1p(df[plays_col])

    print("Creating User-Item Matrix...")
    user_item_matrix = df.pivot(index=user_col, columns=song_col, values='rating').fillna(0)

    R = user_item_matrix.values
    users = user_item_matrix.index
    songs = user_item_matrix.columns
    print(f"Matrix Shape: {R.shape} (Users x Songs)")

    # --- STEP 2: ITEM SIMILARITY ---
    print("\n--- Step 2: Calculating Item-Item Similarity ---")
    start_time = time.time()

    # CRITICAL CHANGE: We Transpose (T) the matrix
    # Now Rows = Songs, Columns = Users
    R_item = R.T

    # Mean Centering (Item-Centric)
    # We subtract the average rating of the SONG (not the user)
    item_means = R_item.mean(axis=1).reshape(-1, 1)
    R_item_centered = R_item - item_means

    print("Calculating Cosine Similarity between Songs...")
    # This creates a (Num_Songs x Num_Songs) matrix
    item_similarity = cosine_similarity(R_item_centered)
    item_similarity[item_similarity < 0] = 0

    print(f"Calculated in {time.time() - start_time:.2f} seconds.")

    # --- STEP 3: RECOMMENDATION ---
    print("\n--- Step 3: Generating Recommendations ---")

    target_user_idx = 0
    target_user_id = users[target_user_idx]
    print(f"Generating for User: {target_user_id}")

    # 1. Get songs the user has already rated
    # We need indices of songs user liked
    user_ratings = R[target_user_idx]
    rated_indices = np.where(user_ratings > 0)[0]

    predictions = {}

    # Candidate Generation: Songs user hasn't seen
    all_indices = np.arange(len(songs))
    candidate_indices = np.setdiff1d(all_indices, rated_indices)

    # Limit candidates for speed (optional)
    candidate_indices = candidate_indices[:500]

    print(f"Scoring {len(candidate_indices)} candidate songs based on user's history...")

    for candidate_idx in candidate_indices:
        # For this candidate song, who are its neighbors?
        # (i.e., Which other songs are similar to this candidate?)
        sim_scores = item_similarity[candidate_idx]

        # We only care about similar songs that the USER HAS RATED
        # (We can't use similarity to a song the user doesn't know)

        # Find intersection: Similar songs AND Rated by User
        # This math is a bit tricky, so we use a loop for clarity

        numerator = 0
        denominator = 0

        # Get Top K similar songs to the candidate
        # (We look at the whole row of similarity)
        neighbor_indices = sim_scores.argsort()[::-1][1:NEIGHBOR_COUNT + 1]

        for neighbor_idx in neighbor_indices:
            # Check if the user actually rated this "neighbor" song
            if neighbor_idx in rated_indices:
                sim = sim_scores[neighbor_idx]

                # User's rating for the neighbor song
                user_rating = user_ratings[neighbor_idx]

                # Item-Based Prediction Formula (Weighted Average)
                # "I liked the neighbor, and this is similar to the neighbor, so I like this."
                numerator += sim * user_rating
                denominator += sim

        if denominator > 0:
            predicted_score = numerator / denominator
            predictions[candidate_idx] = predicted_score

    # --- OUTPUT ---
    top_recs = sorted(predictions.items(), key=lambda x: x[1], reverse=True)[:10]

    print(f"\n🎵 Top 10 Item-Based Recommendations for User {target_user_id[:5]}...:")
    print(f"{'Score':<8} | {'Song Title'}")
    print("-" * 60)

    for song_idx, score in top_recs:
        s_id = songs[song_idx]
        name = song_lookup.get(s_id, "Unknown Title")
        print(f"{score:.4f}   | {name}")


if __name__ == '__main__':
    main()