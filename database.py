import sqlite3
import json
import os

DB_PATH = "news_history.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # News History Table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT,
            fake_conf REAL,
            real_conf REAL,
            verdict TEXT,
            category TEXT,
            keywords TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            trust_count INTEGER DEFAULT 0,
            report_count INTEGER DEFAULT 0
        )
    ''')
    
    conn.commit()
    conn.close()

def save_news(text, fake_conf, real_conf, verdict, category="General", keywords=None):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    keywords_str = json.dumps(keywords) if keywords else "[]"
    
    cursor.execute('''
        INSERT INTO history (text, fake_conf, real_conf, verdict, category, keywords)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (text, fake_conf, real_conf, verdict, category, keywords_str))
    
    conn.commit()
    conn.close()

def get_recent_history(limit=20):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM history ORDER BY timestamp DESC LIMIT ?', (limit,))
    rows = cursor.fetchall()
    conn.close()
    return rows

def update_vote(news_id, vote_type):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    if vote_type == 'trust':
        cursor.execute('UPDATE history SET trust_count = trust_count + 1 WHERE id = ?', (news_id,))
    elif vote_type == 'report':
        cursor.execute('UPDATE history SET report_count = report_count + 1 WHERE id = ?', (news_id,))
    conn.commit()
    conn.close()

def get_category_stats():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT category, COUNT(*), SUM(CASE WHEN verdict LIKE '%FAKE%' THEN 1 ELSE 0 END) as fake_count
        FROM history 
        GROUP BY category
        ORDER BY COUNT(*) DESC
    ''')
    stats = cursor.fetchall()
    conn.close()
    return stats

if __name__ == "__main__":
    init_db()
    print("✅ Database initialized successfully.")
