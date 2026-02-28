from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit
import numpy as np
import pandas as pd
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import re
import nltk
import threading
import time
import os
import requests
import database

# Initialize DB
database.init_db()


# ------------------ NLTK SETUP ------------------

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Force preload WordNet (fix threading crash)
wordnet.ensure_loaded()

stop_words = set(stopwords.words('english'))

# ------------------ FLASK APP ------------------

app = Flask(__name__)

socketio = SocketIO(
    app,
    cors_allowed_origins="*",
    async_mode="threading"
)

# ------------------ CONFIG ------------------

NEWS_API_KEY = "pub_b759931bdcb84993bfc166c4f0f03264"
NEWS_API_URL = "https://newsdata.io/api/1/latest"

# ------------------ LOAD MODEL ------------------

print("✅ Loading model and assets...")

try:
    model = tf.keras.models.load_model("best_fake_news_model.keras")
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    print("✅ Model loaded successfully.")

except Exception as e:
    print(f"❌ Error loading model: {e}")
    model, tokenizer, scaler = None, None, None

MAX_LEN = 150

# ------------------ PREPROCESSING ------------------

def preprocess_text(text):
    lemmatizer = WordNetLemmatizer()  # fresh instance per call
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    tokens = word_tokenize(text)
    tokens = [
        lemmatizer.lemmatize(t)
        for t in tokens
        if t not in stop_words and len(t) > 1
    ]
    return ' '.join(tokens)


def categorize_text(text):
    categories = {
        'Politics': ['government', 'election', 'trump', 'biden', 'policy', 'minister', 'modi', 'congress'],
        'Tech': ['apple', 'google', 'ai', 'phone', 'software', 'tesla', 'meta', 'elon'],
        'Health': ['covid', 'vaccine', 'virus', 'doctor', 'hospital', 'cancer', 'medical'],
        'Sports': ['cricket', 'football', 'fifa', 'ipl', 'olympics', 'match', 'score'],
        'Finance': ['crypto', 'bitcoin', 'stock', 'market', 'bank', 'interest', 'economy']
    }
    text = text.lower()
    for cat, keywords in categories.items():
        if any(kw in text for kw in keywords):
            return cat
    return "General"


def get_batch_predictions(texts):
    if not model or not tokenizer or not scaler:
        return [0.5] * len(texts)

    processed_texts = [preprocess_text(t) for t in texts]
    seq = tokenizer.texts_to_sequences(processed_texts)
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding='post', truncating='post')

    dummy_features = np.zeros((len(texts), scaler.mean_.shape[0]))
    dummy_features = scaler.transform(dummy_features)

    probas = model.predict([padded, dummy_features], verbose=0).flatten()
    
    # Simple keyword extraction logic for explanation
    # In a real scenario, we'd use model weights or LIME/SHAP, 
    # but for now, we'll extract relevant words from the processed text.
    explanations = []
    for i, p_text in enumerate(processed_texts):
        words = p_text.split()
        # Mocking importance: longer words often carry more weight in these models
        # In a real LSTM, we'd look at attention weights if available.
        important_words = sorted(set(words), key=len, reverse=True)[:5]
        explanations.append(important_words)

    return probas.tolist(), explanations

# ------------------ STREAMING ------------------

streaming_event = threading.Event()

def fetch_live_news():
    try:
        print("🌍 Fetching live news...")
        params = {
            'apikey': NEWS_API_KEY,
            'language': 'en'
        }
        response = requests.get(NEWS_API_URL, params=params)
        data = response.json()

        if data.get('status') == 'success':
            return data.get('results', [])
        return []
    except Exception as e:
        print(f"❌ Network Error: {e}")
        return []

def stream_news():
    print("🚀 Streaming thread started...")

    data_path = "fake_news_dataset (1).csv"
    fake_pool = None
    real_pool = None

    if os.path.exists(data_path):
        df = pd.read_csv(data_path).fillna('')
        fake_pool = df[df['label'].str.lower() == 'fake']
        real_pool = df[df['label'].str.lower() == 'real']
        print(f"📂 Loaded: {len(fake_pool)} fake, {len(real_pool)} real")

    while streaming_event.is_set():

        live_articles = fetch_live_news()
        live_items = []

        for article in live_articles:
            text = article.get('description') or article.get('title')
            if text:
                live_items.append((text, "Live"))

        sim_items = []
        count = 3

        if fake_pool is not None and not fake_pool.empty:
            fakes = fake_pool.sample(min(len(fake_pool), count))
            for _, row in fakes.iterrows():
                sim_items.append((row.get('text', ''), "Database (Fake)"))

        if real_pool is not None and not real_pool.empty:
            reals = real_pool.sample(min(len(real_pool), count))
            for _, row in reals.iterrows():
                sim_items.append((row.get('text', ''), "Database (Real)"))

        combined = live_items + sim_items

        if combined:
            texts = [item[0] for item in combined]
            sources = [item[1] for item in combined]

            probas, keywords_list = get_batch_predictions(texts)

            for i, text in enumerate(texts):
                if not streaming_event.is_set():
                    break

                proba = probas[i]
                keywords = keywords_list[i]
                label = "FAKE" if proba >= 0.5 else "REAL"
                category = categorize_text(text)

                # Persist to DB
                database.save_news(text, proba, 1-proba, label, category, keywords)

                data = {
                    'text': text[:300],
                    'fake_conf': f"{proba*100:.2f}",
                    'real_conf': f"{(1-proba)*100:.2f}",
                    'verdict': label,
                    'timestamp': f"{time.strftime('%H:%M:%S')} ({sources[i]})",
                    'keywords': keywords,
                    'category': category
                }

                socketio.emit('news_update', data)
                time.sleep(2.5)

        time.sleep(10)

# ------------------ ROUTES ------------------

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    text = request.form['news_text']
    probas, keywords_list = get_batch_predictions([text])
    proba = probas[0]
    keywords = keywords_list[0]
    category = categorize_text(text)

    label = "FAKE NEWS" if proba >= 0.5 else "REAL NEWS ✅"

    # Persist to DB
    database.save_news(text, proba, 1-proba, label, category, keywords)

    return jsonify({
        'fake_conf': f"{proba*100:.2f}%",
        'real_conf': f"{(1-proba)*100:.2f}%",
        'verdict': label,
        'keywords': keywords,
        'category': category
    })

@app.route('/history')
def history():
    rows = database.get_recent_history(30)
    history_data = []
    for r in rows:
        history_data.append({
            'id': r[0],
            'text': r[1],
            'fake_conf': r[2],
            'real_conf': r[3],
            'verdict': r[4],
            'category': r[5],
            'keywords': json.loads(r[6]),
            'timestamp': r[7],
            'trust': r[8],
            'report': r[9]
        })
    return jsonify(history_data)

@app.route('/vote', methods=['POST'])
def vote():
    news_id = request.json.get('id')
    vote_type = request.json.get('type')
    database.update_vote(news_id, vote_type)
    return jsonify({'status': 'success'})

@app.route('/trending')
def trending():
    stats = database.get_category_stats()
    trending_data = []
    for s in stats:
        trending_data.append({
            'category': s[0],
            'total': s[1],
            'fake': s[2] or 0
        })
    return jsonify(trending_data)

# ------------------ SOCKET EVENTS ------------------

@socketio.on('connect')
def handle_connect():
    print('Client connected')
    emit('status', {'msg': 'Connected'})

@socketio.on('start_stream')
def handle_start_stream():
    if not streaming_event.is_set():
        streaming_event.set()
        socketio.start_background_task(stream_news)
        emit('status', {'msg': 'Stream Started'})

@socketio.on('stop_stream')
def handle_stop_stream():
    streaming_event.clear()
    emit('status', {'msg': 'Stream Stopped'})

# ------------------ MAIN ------------------

if __name__ == "__main__":
    socketio.run(
        app,
        host="127.0.0.1",
        port=5050,
        debug=False
    )