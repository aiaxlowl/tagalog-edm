import pandas as pd
import random
import re
import os
import numpy as np

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def train_and_evaluate_classifier(classifier, X, y, params=None):
    """
    Train and evaluate a classifier.

    Args:
        classifier: The sklearn classifier class.
        X: Feature matrix.
        y: Target labels.
        params (dict, optional): Parameters for the classifier.

    Returns:
        model: Trained model.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    if params:
        model = classifier(**params)
    else:
        model = classifier()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    conf_mat = confusion_matrix(y_test, y_pred)

    print(f"Accuracy: {accuracy}")
    print("Confusion Matrix:\n", conf_mat)
    print(classification_report(y_test, y_pred))

    return model

def sample_songs(data, emotion_column, sample_size=70):
    """
    Sample songs per emotion category.

    Args:
        data (pd.DataFrame): DataFrame with emotion labels.
        emotion_column (str): Column name for emotion labels.
        sample_size (int): Number of samples per emotion.

    Returns:
        pd.DataFrame: Sampled DataFrame.
    """
    sampled = []
    for emotion in range(4):  # Assuming 0-3 for emotions
        filtered = data[data[emotion_column] == emotion]
        sampled.extend(random.sample(filtered.index.tolist(), min(sample_size, len(filtered))))

    return data.loc[sampled]

def annotate_unannotated_songs(annotated_data, unannotated_data, model, vectorizer):
    """
    Use trained model to annotate unannotated songs.

    Args:
        annotated_data (pd.DataFrame): Data used for training.
        unannotated_data (pd.DataFrame): Data to annotate.
        model: Trained classifier.
        vectorizer: Fitted vectorizer.

    Returns:
        pd.DataFrame: Annotated data.
    """
    # Assuming lyrics column is 'lyrics'
    X_unannotated = vectorizer.transform(unannotated_data['lyrics'])
    predictions = model.predict(X_unannotated)
    unannotated_data['predicted_emotion'] = predictions
    return unannotated_data

if __name__ == "__main__":
    # Load data
    data = pd.read_excel("data/processed/cleaned_songs.xlsx")

    # Sample for training
    sampled_data = sample_songs(data, 'ground_truth_emotion')

    # Vectorize
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(sampled_data['lyrics'])
    y = sampled_data['ground_truth_emotion']

    # Train Logistic Regression
    lr_params = {'random_state': 42, 'max_iter': 1000}
    model = train_and_evaluate_classifier(LogisticRegression, X, y, lr_params)

    # Example: Annotate unannotated (assuming some data without labels)
    # unannotated = pd.read_csv("data/processed/filtered_tagalog_songs.csv")
    # annotated = annotate_unannotated_songs(sampled_data, unannotated, model, vectorizer)
    # annotated.to_csv("data/processed/annotated_songs.csv", index=False)