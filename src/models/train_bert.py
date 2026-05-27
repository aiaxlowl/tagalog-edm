from transformers import TFAutoModel, AutoTokenizer
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers.schedules import ExponentialDecay
import seaborn as sns
import matplotlib.pyplot as plt

MODEL_NAME = "jcblaise/roberta-tagalog-base"
MAX_LENGTH = 128

def load_data(train_path, test_path):
    """
    Load training and testing data.

    Args:
        train_path (str): Path to training data Excel.
        test_path (str): Path to testing data Excel.

    Returns:
        tuple: (train_df, test_df)
    """
    train_set = pd.read_excel(train_path)
    test_set = pd.read_excel(test_path)
    return train_set, test_set

def tokenize_data(data, tokenizer):
    """
    Tokenize lyrics for BERT input.

    Args:
        data (pd.DataFrame): Data with 'lyrics' column.
        tokenizer: Hugging Face tokenizer.

    Returns:
        tuple: (input_ids, attention_masks)
    """
    input_ids = []
    attention_masks = []

    for text in data["lyrics"]:
        tokens = tokenizer.encode_plus(text, max_length=MAX_LENGTH,
                                       truncation=True, padding='max_length',
                                       add_special_tokens=True, return_attention_mask=True,
                                       return_token_type_ids=False, return_tensors='tf')
        input_ids.append(np.asarray(tokens["input_ids"]).reshape(MAX_LENGTH,))
        attention_masks.append(np.asarray(tokens["attention_mask"]).reshape(MAX_LENGTH,))

    return np.asarray(input_ids), np.asarray(attention_masks)

def one_hot_encode_labels(data, num_classes=4):
    """
    One-hot encode emotion labels.

    Args:
        data (pd.DataFrame): Data with 'emotion_annotation' column.
        num_classes (int): Number of emotion classes.

    Returns:
        np.array: One-hot encoded labels.
    """
    labels = []
    for _, row in data.iterrows():
        label = np.zeros(num_classes)
        label[row["emotion_annotation"]] = 1
        labels.append(label)
    return np.asarray(labels)

def build_model(model_name, num_classes=4):
    """
    Build BERT-based model.

    Args:
        model_name (str): Pre-trained model name.
        num_classes (int): Number of output classes.

    Returns:
        tf.keras.Model: Compiled model.
    """
    bert_model = TFAutoModel.from_pretrained(model_name)

    input_ids = tf.keras.layers.Input(shape=(MAX_LENGTH,), dtype=tf.int32, name="input_ids")
    attention_mask = tf.keras.layers.Input(shape=(MAX_LENGTH,), dtype=tf.int32, name="attention_mask")

    embeddings = bert_model(input_ids, attention_mask=attention_mask)[0]
    pooled_output = embeddings[:, 0, :]  # CLS token

    dense = tf.keras.layers.Dense(256, activation='relu')(pooled_output)
    dropout = tf.keras.layers.Dropout(0.3)(dense)
    output = tf.keras.layers.Dense(num_classes, activation='softmax')(dropout)

    model = tf.keras.Model(inputs=[input_ids, attention_mask], outputs=output)

    lr_schedule = ExponentialDecay(initial_learning_rate=2e-5, decay_steps=10000, decay_rate=0.9)
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

    model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def train_model(model, train_data, val_data, epochs=10):
    """
    Train the model.

    Args:
        model: Keras model.
        train_data: Training dataset.
        val_data: Validation dataset.
        epochs (int): Number of epochs.

    Returns:
        history: Training history.
    """
    early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

    history = model.fit(train_data, validation_data=val_data, epochs=epochs, callbacks=[early_stopping])
    return history

def evaluate_model(model, test_data, test_labels):
    """
    Evaluate the model.

    Args:
        model: Trained model.
        test_data: Test input data.
        test_labels: True labels.
    """
    predictions = model.predict(test_data)
    pred_labels = np.argmax(predictions, axis=1)
    true_labels = np.argmax(test_labels, axis=1)

    print("Accuracy:", accuracy_score(true_labels, pred_labels))
    print("Confusion Matrix:\n", confusion_matrix(true_labels, pred_labels))
    print(classification_report(true_labels, pred_labels))

if __name__ == "__main__":
    # Load data
    train_set, test_set = load_data("data/processed/training_set.xlsx", "data/processed/testing_set.xlsx")

    # Prepare data
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_input_ids, train_attention_masks = tokenize_data(train_set, tokenizer)
    test_input_ids, test_attention_masks = tokenize_data(test_set, tokenizer)

    train_labels = one_hot_encode_labels(train_set)
    test_labels = one_hot_encode_labels(test_set)

    # Build and train model
    model = build_model(MODEL_NAME)
    train_dataset = tf.data.Dataset.from_tensor_slices(({"input_ids": train_input_ids, "attention_mask": train_attention_masks}, train_labels)).batch(16)
    test_dataset = tf.data.Dataset.from_tensor_slices(({"input_ids": test_input_ids, "attention_mask": test_attention_masks}, test_labels)).batch(16)

    history = train_model(model, train_dataset, test_dataset)

    # Evaluate
    evaluate_model(model, test_dataset, test_labels)

    # Save model
    model.save("models/saved_models/bert_emotion_model")