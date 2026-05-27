import os

# Repository root directory
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Paths
DATA_RAW_DIR = os.path.join(ROOT_DIR, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(ROOT_DIR, "data", "processed")
SAMPLED_DIR = os.path.join(ROOT_DIR, "data", "sampled")

MODELS_DIR = os.path.join(ROOT_DIR, "models")
EXPERIMENTS_DIR = os.path.join(ROOT_DIR, "experiments")
LOGS_DIR = os.path.join(EXPERIMENTS_DIR, "logs")
RESULTS_DIR = os.path.join(EXPERIMENTS_DIR, "results")


# Model parameters
BERT_MODEL_NAME = "jcblaise/roberta-tagalog-base"
MAX_SEQUENCE_LENGTH = 128
NUM_EMOTIONS = 4
EMOTION_LABELS = ['Happy', 'Sad', 'Angry', 'Relaxed']

# Training parameters
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 2e-5
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Sampling
SAMPLE_SIZE_PER_EMOTION = 70

# File names
RAW_SONG_LYRICS = os.path.join(DATA_RAW_DIR, "song_lyrics.csv")
FILTERED_SONGS = os.path.join(DATA_PROCESSED_DIR, "filtered_tagalog_songs.csv")
CLEANED_SONGS = os.path.join(DATA_PROCESSED_DIR, "cleaned_songs.xlsx")
TRAINING_SET = os.path.join(DATA_PROCESSED_DIR, "training_set.xlsx")
TESTING_SET = os.path.join(DATA_PROCESSED_DIR, "testing_set.xlsx")