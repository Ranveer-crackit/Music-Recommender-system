import pandas as pd
import os

# --- CONFIGURATION ---
DATA_DIR = '../data'
# Input 1: Your filtered user history (Created in Day 1)
TRIPLETS_FILE = os.path.join(DATA_DIR, 'clean_triplets.csv')
# Input 2: The Metadata Bridge (Downloaded)
MAPPING_FILE = os.path.join(DATA_DIR, 'unique_tracks.txt')
# Output: The Final Combined File
OUTPUT_FILE = os.path.join(DATA_DIR, 'final_mapped_data.csv')


def main():
    print("--- 1. Loading Metadata ---")
    try:
        # Load Track info
        df_mapping = pd.read_csv(MAPPING_FILE, sep='<SEP>', engine='python',
                                 names=['track_id', 'song_id', 'artist', 'title'])

        # Clean up duplicates
        df_mapping = df_mapping.drop_duplicates(subset='song_id')

        # Handle missing titles
        df_mapping['artist'] = df_mapping['artist'].fillna("Unknown Artist")
        df_mapping['title'] = df_mapping['title'].fillna("Unknown Title")

        print(f"✅ Loaded Metadata: {len(df_mapping)} unique songs.")
    except Exception as e:
        print(f"❌ Error loading metadata: {e}")
        return

    print("\n--- 2. Loading Cleaned User History ---")
    try:
        # Load the data you filtered yesterday
        df_history = pd.read_csv(TRIPLETS_FILE)
        print(f"✅ Loaded History: {len(df_history)} interactions.")

        # DEBUG: Print columns to be sure
        print(f"   Columns found: {list(df_history.columns)}")

    except Exception as e:
        print(f"❌ Error loading clean_triplets.csv: {e}")
        return

    print("\n--- 3. Merging Data ---")

    # --- THE FIX IS HERE ---
    # We use 'left_on' for the history file (which likely uses 'song')
    # We use 'right_on' for the mapping file (which uses 'song_id')
    merged_df = pd.merge(df_history, df_mapping[['song_id', 'title', 'artist']],
                         left_on='song', right_on='song_id', how='inner')

    # Optional: Clean up the duplicate column after merge
    if 'song_id' in merged_df.columns and 'song' in merged_df.columns:
        merged_df = merged_df.drop(columns=['song_id'])

    if not merged_df.empty:
        print(f"🎉 SUCCESS! Matched {len(merged_df)} rows.")
        print("Here is what your data looks like:")
        print("-" * 80)
        for index, row in merged_df.head(5).iterrows():
            # Handle column name variation for printing
            user_val = row['user'] if 'user' in row else row['user_id']
            print(f"User {user_val[:5]}... -> '{row['title']}' by {row['artist']}")
        print("-" * 80)

        print("\n--- 4. Saving to CSV ---")
        merged_df.to_csv(OUTPUT_FILE, index=False)
        print(f"✅ File saved to: {OUTPUT_FILE}")
    else:
        print("❌ ERROR: No matches found. Check if your Song IDs look the same in both files.")


if __name__ == '__main__':
    main()
#
# import pandas as pd
# import os
#
# # --- CONFIGURATION ---
# DATA_DIR = '../data'
# # Input 1: The Raw User History
# TRIPLETS_FILE = os.path.join(DATA_DIR, 'train_triplets.txt')
# # Input 2: The Metadata Bridge
# MAPPING_FILE = os.path.join(DATA_DIR, 'unique_tracks.txt')
# # Output: The Final Combined File
# OUTPUT_FILE = os.path.join(DATA_DIR, 'final_mapped_data.csv')
#
# # --- SAFETY SETTINGS ---
# # ⚠️ CRITICAL: Do not set this to None unless you have 32GB+ RAM
# # 200,000 rows is enough for a great "User-User" demo
# ROWS_TO_LOAD = 200000
#
#
# def main():
#     print("--- 1. Loading Metadata ---")
#     try:
#         # Load Track info
#         df_mapping = pd.read_csv(MAPPING_FILE, sep='<SEP>', engine='python',
#                                  names=['track_id', 'song_id', 'artist', 'title'])
#
#         # Clean up duplicates
#         df_mapping = df_mapping.drop_duplicates(subset='song_id')
#
#         # Handle missing titles
#         df_mapping['artist'] = df_mapping['artist'].fillna("Unknown Artist")
#         df_mapping['title'] = df_mapping['title'].fillna("Unknown Title")
#
#         print(f"✅ Loaded Metadata: {len(df_mapping)} unique songs.")
#     except Exception as e:
#         print(f"❌ Error loading metadata: {e}")
#         return
#
#     print(f"\n--- 2. Loading Raw History (First {ROWS_TO_LOAD} rows) ---")
#     try:
#         # IMPORTANT CHANGE FOR RAW FILE:
#         # 1. sep='\t' (It is tab separated)
#         # 2. header=None (It has no column names)
#         # 3. names=[...] (We assign names manually)
#         df_history = pd.read_csv(TRIPLETS_FILE, sep='\t', header=None, nrows=ROWS_TO_LOAD,
#                                  names=['user_id', 'song_id', 'play_count'])
#
#         print(f"✅ Loaded History: {len(df_history)} interactions.")
#     except Exception as e:
#         print(f"❌ Error loading train_triplets.txt: {e}")
#         return
#
#     print("\n--- 3. Merging Data ---")
#     # Combine History + Metadata
#     # Since we manually named the column 'song_id' above, it matches 'song_id' in mapping
#     merged_df = pd.merge(df_history, df_mapping[['song_id', 'title', 'artist']],
#                          on='song_id', how='inner')
#
#     if not merged_df.empty:
#         print(f"🎉 SUCCESS! Matched {len(merged_df)} rows.")
#         print("Sample Data:")
#         print("-" * 80)
#         for index, row in merged_df.head(5).iterrows():
#             print(f"User {row['user_id'][:5]}... -> '{row['title']}' by {row['artist']}")
#         print("-" * 80)
#
#         print("\n--- 4. Saving to CSV ---")
#         merged_df.to_csv(OUTPUT_FILE, index=False)
#         print(f"✅ File saved to: {OUTPUT_FILE}")
#     else:
#         print("❌ ERROR: No matches found.")
#
#
# if __name__ == '__main__':
#     main()