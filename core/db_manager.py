"""
Database manager for the Paddle Impact Pro Analyzer.
Uses SQLite to store Player Profiles and their evaluation sessions.
"""
import sqlite3
import json
from pathlib import Path

DB_PATH = Path("paddle_impact.db")

def get_connection():
    # Helper to get a database connection
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_connection()
    c = conn.cursor()
    
    # Table for players
    c.execute('''
        CREATE TABLE IF NOT EXISTS players (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            email TEXT
        )
    ''')
    
    # Table for player sessions
    c.execute('''
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            player_id INTEGER,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            bat_type TEXT,
            bat_weight REAL,
            stroke_type TEXT,
            total_hits INTEGER,
            sweet_spot_percent REAL,
            surrounding_percent REAL,
            edge_percent REAL,
            accuracy REAL,
            consistency REAL,
            recommendation_category TEXT,
            recommendation_action TEXT,
            FOREIGN KEY(player_id) REFERENCES players(id)
        )
    ''')
    conn.commit()
    conn.close()

def get_or_create_player(name, email=""):
    conn = get_connection()
    c = conn.cursor()
    
    # Try to find
    c.execute('SELECT * FROM players WHERE name = ?', (name,))
    player = c.fetchone()
    
    if player is None:
        c.execute('INSERT INTO players (name, email) VALUES (?, ?)', (name, email))
        conn.commit()
        player_id = c.lastrowid
        player = {'id': player_id, 'name': name, 'email': email}
    else:
        player = dict(player)
        
    conn.close()
    return player

def save_session(player_id, session_data):
    """
    session_data should be a dict with:
    bat_type, bat_weight, stroke_type, total_hits, sweet_spot_percent,
    surrounding_percent, edge_percent, accuracy, consistency,
    recommendation_category, recommendation_action
    """
    conn = get_connection()
    c = conn.cursor()
    c.execute('''
        INSERT INTO sessions (
            player_id, bat_type, bat_weight, stroke_type, total_hits,
            sweet_spot_percent, surrounding_percent, edge_percent,
            accuracy, consistency, recommendation_category, recommendation_action
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        player_id,
        session_data.get('bat_type'),
        session_data.get('bat_weight'),
        session_data.get('stroke_type'),
        session_data.get('total_hits', 0),
        session_data.get('sweet_spot_percent', 0.0),
        session_data.get('surrounding_percent', 0.0),
        session_data.get('edge_percent', 0.0),
        session_data.get('accuracy', 0.0),
        session_data.get('consistency', 0.0),
        session_data.get('recommendation_category', ''),
        session_data.get('recommendation_action', '')
    ))
    conn.commit()
    conn.close()
    conn.commit()
    session_id = c.lastrowid
    conn.close()
    return session_id

def get_player_sessions(player_id):
    conn = get_connection()
    c = conn.cursor()
    c.execute('SELECT * FROM sessions WHERE player_id = ? ORDER BY timestamp DESC', (player_id,))
    sessions = [dict(row) for row in c.fetchall()]
    conn.close()
    return sessions

def get_all_players():
    conn = get_connection()
    c = conn.cursor()
    c.execute('SELECT * FROM players ORDER BY name')
    players = [dict(row) for row in c.fetchall()]
    conn.close()
    return players

def get_player(player_id):
    conn = get_connection()
    c = conn.cursor()
    c.execute('SELECT * FROM players WHERE id = ?', (player_id,))
    player = c.fetchone()
    conn.close()
    return dict(player) if player else None

def update_player(player_id, name=None, email=None):
    conn = get_connection()
    c = conn.cursor()
    if name and email:
        c.execute('UPDATE players SET name = ?, email = ? WHERE id = ?', (name, email, player_id))
    elif name:
        c.execute('UPDATE players SET name = ? WHERE id = ?', (name, player_id))
    elif email:
        c.execute('UPDATE players SET email = ? WHERE id = ?', (email, player_id))
    conn.commit()
    conn.close()
    return True

def delete_player(player_id):
    conn = get_connection()
    c = conn.cursor()
    # Delete sessions first due to FK
    c.execute('DELETE FROM sessions WHERE player_id = ?', (player_id,))
    c.execute('DELETE FROM players WHERE id = ?', (player_id,))
    conn.commit()
    conn.close()
    return True

def delete_session(session_id):
    conn = get_connection()
    c = conn.cursor()
    c.execute('DELETE FROM sessions WHERE id = ?', (session_id,))
    conn.commit()
    conn.close()
    return True

def get_player_stats_summary(player_id):
    conn = get_connection()
    c = conn.cursor()
    c.execute('''
        SELECT 
            COUNT(*) as total_sessions,
            AVG(total_hits) as avg_hits,
            AVG(sweet_spot_percent) as avg_sweet_spot,
            AVG(accuracy) as avg_accuracy,
            MAX(accuracy) as best_accuracy
        FROM sessions 
        WHERE player_id = ?
    ''', (player_id,))
    stats = c.fetchone()
    conn.close()
    return dict(stats) if stats else None

