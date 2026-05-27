import pandas as pd
import re
import numpy as np
import os

def clean_lyrics(lyrics):
    """
    Clean and normalize lyrics text to remove noise and prepare for analysis.
    
    This function standardizes lyrics by:
    1. Converting to lowercase for consistency
    2. Removing URLs and web links
    3. Removing credit/attribution lines (Lyrics by:, Produced by:, etc.)
    4. Removing metadata headers (Lyrics of Song - Artist)
    5. Removing structural markers ([Verse 1], -Hook-, etc.)
    6. Removing speaker labels (Artist:, Chorus:, etc.)
    7. Removing structural/generic labels (chorus, verse, intro, etc.)
    8. Removing metadata keyword lines (listen, download, etc.)
    9. Preserving Filipino contractions (ako'y → akoy, ako't → akot)
    10. Removing non-alphabetic characters (only keeps letters and spaces)
    
    Args:
        lyrics (str): The raw lyrics text to clean.

    Returns:
        str: The cleaned, normalized lyrics text.
    """
    if not isinstance(lyrics, str):
        return ""

    # Step 1: Normalize to lowercase
    lyrics = lyrics.lower()
    
    # Step 2: Replace newlines with spaces for processing
    lyrics = lyrics.replace('\r', ' ').replace('\n', ' ')
    
    # Step 3: Remove URLs and web links
    lyrics = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', ' ', lyrics)
    
    # Step 4: Remove credit/attribution lines
    lyrics = re.sub(r'\b(?:lyrics|produced|written|composed|arranged|mixed|mastered)\s+by[:\s]+[^\s]+(?:\s*/\s*[^\s]+)*', ' ', lyrics, flags=re.IGNORECASE)
    
    # Step 5: Remove metadata headers like "Lyrics of Song - Artist"
    lyrics = re.sub(r'\blyrics\s+of\s+[^\s]+(?:\s*[\u2013\u2014\-]\s*[^\s]+)*', ' ', lyrics, flags=re.IGNORECASE)
    
    # Step 6: Remove bracketed or parenthesized content
    lyrics = re.sub(r'[\[\(\{][^\]\)\}]*[\]\)\}]', ' ', lyrics)
    # Also remove dash-enclosed markers like -Hook-, -Verse-
    lyrics = re.sub(r'-\w+-\s*', ' ', lyrics)
    
    # Step 7: Remove speaker/artist annotation labels (e.g., "Artist:" or "Chorus:")
    lyrics = re.sub(
        r'(?:(?:^|\s)(?:[a-z0-9\.\-\'\s]{1,30}):\s*)',
        ' ',
        lyrics,
    )

    # Step 8: Remove structural/generic labels that aren't part of actual lyrics
    lyrics = re.sub(
        r'\b(?:chorus|verse|intro|outro|bridge|refrain|hook|solo|interlude|pre[\s-]?chorus|post[\s-]?chorus|repeat|instrumental|x\d+|choros|refrains?|hooks?|solos?|interludes?|instrumentals?)\b[:\-]?',
        ' ',
        lyrics,
    )

    # Step 9: Remove lines that are metadata keywords (listen, download, etc.)
    lines = lyrics.split()
    cleaned_lines = []
    for line in lines:
        if len(line.split()) <= 3 and any(word in line for word in ['listen', 'download', 'video', 'audio', 'song', 'album', 'track']):
            continue
        cleaned_lines.append(line)
    lyrics = ' '.join(cleaned_lines)

    # Step 10: Handle apostrophes in Filipino contractions (e.g., ako'y → akoy, ako't → akot)
    # Replace apostrophes with empty string so contractions stay as one word
    lyrics = lyrics.replace("'", "")
    
    # Step 11: Remove all non-alphabetic characters (numbers, punctuation - only keep letters and spaces)
    lyrics = re.sub(r'[^a-z\s]', ' ', lyrics)
    
    # Step 12: Normalize whitespace (remove multiple spaces, strip leading/trailing)
    lyrics = re.sub(r'\s+', ' ', lyrics).strip()
    
    return lyrics

def load_and_clean_data(file_path, output_path=None):
    """
    Load data from Excel, clean lyrics, and optionally save back.

    Args:
        file_path (str): Path to the input Excel file.
        output_path (str, optional): Path to save the cleaned data. If None, returns the DataFrame.

    Returns:
        pd.DataFrame: The cleaned DataFrame.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File {file_path} not found.")

    data = pd.read_excel(file_path)
    data['LYRICS'] = data['LYRICS'].apply(clean_lyrics)

    if output_path:
        data.to_excel(output_path, index=False)
        print(f"Cleaned data saved to {output_path}")

    return data

def calculate_ground_truth(data):
    """
    Calculate ground truth emotion based on majority vote (at least 2 out of 3 annotators agree).

    Args:
        data (pd.DataFrame): DataFrame with annotation columns.

    Returns:
        pd.DataFrame: DataFrame with added 'ground_truth_emotion' column.
    """
    annotations_columns = ["Annotator 1", "Annotator 2", "Annotator 3"]
    emotions = ['Happy', 'Sad', 'Angry', 'Relaxed']

    def get_majority(row):
        counts = [row['Happy'], row['Sad'], row['Angry'], row['Relaxed']]
        max_count = max(counts)
        if max_count >= 2:  # At least 2 agree
            return emotions[counts.index(max_count)]
        return None  # Discard if no majority

    data['ground_truth_emotion'] = data.apply(get_majority, axis=1)
    return data

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

if __name__ == "__main__":
    # Example usage using repo-root-relative paths
    input_file = os.path.join(ROOT_DIR, "data", "raw", "initial_songs.xlsx")
    output_file = os.path.join(ROOT_DIR, "data", "processed", "cleaned_songs.xlsx")
    cleaned_data = load_and_clean_data(input_file, output_file)
    cleaned_data = calculate_ground_truth(cleaned_data)
    print("Data cleaning and ground truth calculation completed.")