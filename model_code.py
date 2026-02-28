#!/usr/bin/env python3


import os
import re
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from tensorflow.keras.layers import LSTM, Dense, Dropout, Embedding, Bidirectional, Input, Concatenate
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import ModelCheckpoint

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# --- Setup ---
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# --- NLTK setup ---
import nltk
required_nltk_packages = ["stopwords", "wordnet", "omw-1.4", "punkt"]
for pkg in required_nltk_packages:
    try:
        nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        print(f"Downloading missing NLTK resource: {pkg}")
        nltk.download(pkg, quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


# ---------- FakeNewsDetector Class ----------
class FakeNewsDetector:
    def __init__(self, vocab_size=15000, max_sequence_length=150):
        self.model = None
        self.tokenizer = None
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.vocab_size = vocab_size
        self.max_sequence_length = max_sequence_length

    def load_and_preprocess_data(self):
        DATA_PATH = os.path.join(os.path.dirname(__file__), "fake_news_dataset (1).csv")
        if not os.path.exists(DATA_PATH):
            raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

        print(f"📂 Loading dataset from: {DATA_PATH}")
        df = pd.read_csv(DATA_PATH)
        df = df.fillna('')
        if 'label' not in df.columns:
            raise ValueError("Dataset must include a 'label' column.")
        return df

    def preprocess_text(self, text):
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        tokens = word_tokenize(text)
        stop_words = set(stopwords.words('english'))
        tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
        lemmatizer = WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(t) for t in tokens]
        return ' '.join(tokens)

    def extract_features(self, df):
        print("🧹 Preprocessing text data...")
        # Use 'title' column if 'text' is not present
        if 'text' not in df.columns and 'title' in df.columns:
            df['text'] = df['title']
        elif 'text' not in df.columns:
            df['text'] = ''
        
        df['processed_text'] = df['text'].apply(self.preprocess_text)

        numerical_features = []
        categorical_features = ['author', 'source', 'category']
        for feat in categorical_features:
            if feat in df.columns:
                df[feat] = df[feat].astype(str)
                le = LabelEncoder()
                df[f'{feat}_encoded'] = le.fit_transform(df[feat])
                numerical_features.append(f'{feat}_encoded')

        X_numerical = df[numerical_features].astype(float).values if numerical_features else np.zeros((len(df), 1))
        self.scaler.fit(X_numerical)
        X_numerical = self.scaler.transform(X_numerical)

        texts = df['processed_text'].tolist()
        self.tokenizer = Tokenizer(num_words=self.vocab_size, oov_token='<OOV>')
        self.tokenizer.fit_on_texts(texts)
        sequences = self.tokenizer.texts_to_sequences(texts)
        X_text = pad_sequences(sequences, maxlen=self.max_sequence_length, padding='post', truncating='post')

        # Explicitly map labels: Fake=1, Real=0
        df['label_encoded'] = df['label'].str.lower().map({'fake': 1, 'real': 0}).fillna(0).astype(int)
        y = df['label_encoded'].values
        return X_text, X_numerical, y, X_numerical.shape[1]

    def create_hybrid_model(self, num_features):
        text_input = Input(shape=(self.max_sequence_length,), name='text_input')
        x = Embedding(input_dim=self.vocab_size, output_dim=128, mask_zero=True)(text_input)
        x = Bidirectional(LSTM(64, return_sequences=True))(x)
        x = Dropout(0.3)(x)
        x = Bidirectional(LSTM(32))(x)
        x = Dropout(0.3)(x)
        text_branch = x

        num_input = Input(shape=(num_features,), name='num_input')
        n = Dense(64, activation='relu')(num_input)
        n = Dropout(0.2)(n)
        n = Dense(32, activation='relu')(n)
        n = Dropout(0.2)(n)

        combined = Concatenate()([text_branch, n])
        combined = Dense(64, activation='relu')(combined)
        combined = Dropout(0.3)(combined)
        combined = Dense(32, activation='relu')(combined)
        output = Dense(1, activation='sigmoid')(combined)

        model = Model(inputs=[text_input, num_input], outputs=output)
        model.compile(optimizer='adam', loss='binary_crossentropy',
                      metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()])
        return model

    def train_and_evaluate(self):
        df = self.load_and_preprocess_data()
        X_text, X_num, y, num_feats = self.extract_features(df)
        stratify = y if len(np.unique(y)) > 1 else None

        X_text_train, X_text_test, X_num_train, X_num_test, y_train, y_test = train_test_split(
            X_text, X_num, y, test_size=0.2, random_state=42, stratify=stratify
        )

        self.model = self.create_hybrid_model(num_feats)
        print(self.model.summary())

        checkpoint = ModelCheckpoint('best_fake_news_model.keras', monitor='val_accuracy', save_best_only=True, verbose=1)
        early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=0.00001)

        self.model.fit(
            [X_text_train, X_num_train], y_train,
            validation_split=0.2,
            epochs=30,
            batch_size=64,
            callbacks=[checkpoint, early_stop, reduce_lr],
            verbose=1
        )

        print("🔎 Evaluating model...")
        preds = (self.model.predict([X_text_test, X_num_test]) >= 0.5).astype(int)
        print(classification_report(y_test, preds))
        print("✅ Accuracy:", accuracy_score(y_test, preds))

        cm = confusion_matrix(y_test, preds)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.show()

        # Save tokenizer and scaler
        with open("tokenizer.pkl", "wb") as f:
            pickle.dump(self.tokenizer, f)
        with open("scaler.pkl", "wb") as f:
            pickle.dump(self.scaler, f)


# ---------- Run Script ----------
if __name__ == "__main__":
    model_path = "best_fake_news_model.keras"
    detector = FakeNewsDetector()

    try:
        if os.path.exists(model_path):
            print("✅ Loading saved model...")
            detector.model = load_model(model_path)
            with open("tokenizer.pkl", "rb") as f:
                detector.tokenizer = pickle.load(f)
            with open("scaler.pkl", "rb") as f:
                detector.scaler = pickle.load(f)
        else:
            print("🚀 No saved model found — training new one...")
            detector.train_and_evaluate()
    except Exception as e:
        print(f"⚠️ Model loading failed ({e}), retraining...")
        detector.train_and_evaluate()

    # --- Interactive User Input ---
    print("\n Fake News Detector is ready!")
    print("Type a news headline or article below (or type 'exit' to quit):\n")

    while True:
        user_input = input("📰 News text: ").strip()
        if user_input.lower() == "exit":
            print("👋 Exiting the detector. Goodbye!")
            break

        processed = detector.preprocess_text(user_input)
        seq = detector.tokenizer.texts_to_sequences([processed])
        padded = pad_sequences(seq, maxlen=detector.max_sequence_length, padding='post', truncating='post')
        dummy_features = np.zeros((1, detector.scaler.mean_.shape[0]))
        dummy_features = detector.scaler.transform(dummy_features)

        proba = detector.model.predict([padded, dummy_features])[0][0]
        fake_conf = proba * 100
        real_conf = (1- proba) * 100

        label = "FAKE NEWS " if proba >= 0.5 else "REAL NEWS ✅"

        print("\n🔍 Prediction Results:")
        print("-----------------------")
        print(f"FAKE NEWS Probability : {fake_conf:.2f}%")
        print(f"REAL NEWS Probability : {real_conf:.2f}%")
        print(f"\n🧾 Final Verdict: {label}")
        print("-----------------------\n")
