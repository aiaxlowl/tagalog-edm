#!/usr/bin/env python3
"""
Run the full emotion recognition pipeline.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from transformers import AutoTokenizer
import tensorflow as tf

from src.data.filtering import filter_tagalog_songs
from src.data.cleaning import load_and_clean_data, calculate_ground_truth
from src.models.train_classifiers import sample_songs, train_and_evaluate_classifier
from src.models.train_bert import load_data, tokenize_data, one_hot_encode_labels, build_model, train_model, evaluate_model
from src.utils.config import *
from src.utils.logging import setup_logging
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

def main():
    logger = setup_logging("pipeline.log")
    logger.info("Starting emotion recognition pipeline")

    try:
        # Step 1: Filter songs
        logger.info("Step 1: Filtering Tagalog songs")
        filter_tagalog_songs(RAW_SONG_LYRICS, FILTERED_SONGS)

        # Step 2: Clean data
        logger.info("Step 2: Cleaning data")
        cleaned_data = load_and_clean_data(CLEANED_SONGS, CLEANED_SONGS)
        cleaned_data = calculate_ground_truth(cleaned_data)

        # Step 3: Sample and train classifiers
        logger.info("Step 3: Training traditional classifiers")
        sampled_data = sample_songs(cleaned_data, 'ground_truth_emotion', SAMPLE_SIZE_PER_EMOTION)
        vectorizer = TfidfVectorizer()
        X = vectorizer.fit_transform(sampled_data['lyrics'])
        y = sampled_data['ground_truth_emotion']
        lr_params = {'random_state': RANDOM_STATE, 'max_iter': 1000}
        model = train_and_evaluate_classifier(LogisticRegression, X, y, lr_params)

        # Step 4: Train BERT (assuming training/test sets exist)
        logger.info("Step 4: Training BERT model")
        if os.path.exists(TRAINING_SET) and os.path.exists(TESTING_SET):
            train_set, test_set = load_data(TRAINING_SET, TESTING_SET)
            tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
            train_input_ids, train_attention_masks = tokenize_data(train_set, tokenizer)
            test_input_ids, test_attention_masks = tokenize_data(test_set, tokenizer)
            train_labels = one_hot_encode_labels(train_set)
            test_labels = one_hot_encode_labels(test_set)

            bert_model = build_model(BERT_MODEL_NAME)
            train_dataset = tf.data.Dataset.from_tensor_slices(
                ({"input_ids": train_input_ids, "attention_mask": train_attention_masks}, train_labels)
            ).batch(BATCH_SIZE)
            test_dataset = tf.data.Dataset.from_tensor_slices(
                ({"input_ids": test_input_ids, "attention_mask": test_attention_masks}, test_labels)
            ).batch(BATCH_SIZE)

            history = train_model(bert_model, train_dataset, test_dataset, EPOCHS)
            evaluate_model(bert_model, test_dataset, test_labels)
            bert_model.save(os.path.join(MODELS_DIR, "saved_models/bert_emotion_model"))
        else:
            logger.warning("Training/test sets not found. Skipping BERT training.")

        logger.info("Pipeline completed successfully")

    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()