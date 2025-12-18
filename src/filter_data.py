import pandas as pd
import os

# CONFIGURATION
DATA_DIR = '../data'
INPUT_FILE = os.path.join(DATA_DIR, 'train_triplets.txt')
OUTPUT_FILE = os.path.join(DATA_DIR, 'clean_triplets.csv')

# SETTINGS (Adjust these if your RAM crashes)
MIN_SONG_PLAYS = 500  # Song must be listened to by 50 users
MIN_USER_PLAYS = 20   # User must have listened to 20 songs
ROWS_TO_LOAD = 1000000 # Load 1 million rows first to test. Set to None for full file.

def main():
    print("--- 1. Loading Raw Data ---")
    # Triplets format: User ID, Song ID, Play Count
    df = pd.read_csv(INPUT_FILE, sep='\t', header=None,
                     names=['user', 'song', 'plays'], nrows=ROWS_TO_LOAD)
    print(f"Loaded {len(df)} rows.")

    print("\n--- 2. Filtering Unpopular Songs ---")
    song_counts = df.groupby('song')['plays'].count()
    popular_songs = song_counts[song_counts >= MIN_SONG_PLAYS].index
    df = df[df['song'].isin(popular_songs)]
    print(f"Rows after song filter: {len(df)}")

    print("\n--- 3. Filtering Inactive Users ---")
    user_counts = df.groupby('user')['plays'].count()
    active_users = user_counts[user_counts >= MIN_USER_PLAYS].index
    df = df[df['user'].isin(active_users)]
    print(f"Rows after user filter: {len(df)}")

    print("\n--- 4. Saving Clean Data ---")
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"✅ Saved clean dataset to: {OUTPUT_FILE}")
    print("You are ready for Day 2!")

if __name__ == '__main__':
    main()