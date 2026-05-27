import pandas as pd
import os

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def filter_tagalog_songs(input_path, output_path):
    """
    Filter songs to include only those with language == 'fil' (Tagalog).

    Args:
        input_path (str): Path to the input CSV file containing song data.
        output_path (str): Path to save the filtered CSV file.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file {input_path} not found.")

    data = pd.read_csv(input_path)
    tagalog_songs = data[data['language'] == 'fil']
    tagalog_songs.to_csv(output_path, index=False)
    print(f"Filtered {len(tagalog_songs)} Tagalog songs saved to {output_path}")

if __name__ == "__main__":
    # Example usage using repo-root-relative paths
    input_file = os.path.join(ROOT_DIR, "data", "raw", "song_lyrics.csv")
    output_file = os.path.join(ROOT_DIR, "data", "processed", "filtered_tagalog_songs.csv")
    filter_tagalog_songs(input_file, output_file)