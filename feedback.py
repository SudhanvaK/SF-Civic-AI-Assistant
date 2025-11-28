import csv
from datetime import datetime
from pathlib import Path
from app_config import FEEDBACK_FILE
import pandas as pd
from typing import Optional

def log_feedback(question: str, answer: str, rating: str, comments: str = "", num_docs: int = 0):
    """
    Log user feedback to CSV file
    
    Args:
        question: User's question
        answer: AI's answer
        rating: 'up' or 'down'
        comments: Optional user comments
        num_docs: Number of documents retrieved
    """
    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    new = not FEEDBACK_FILE.exists()
    
    with FEEDBACK_FILE.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "question", "rating", "comments", "answer_snippet", "num_docs"])
        w.writerow([
            datetime.utcnow().isoformat(),
            question,
            rating,
            comments,
            (answer[:200] + "...") if answer and len(answer) > 200 else answer,
            num_docs
        ])


def get_feedback_stats() -> dict:
    """
    Get analytics from feedback log
    
    Returns:
        Dict with feedback statistics
    """
    if not FEEDBACK_FILE.exists():
        return {
            "total_questions": 0,
            "helpful_count": 0,
            "not_helpful_count": 0,
            "helpful_percentage": 0,
            "recent_feedback": []
        }
    
    try:
        df = pd.read_csv(FEEDBACK_FILE)
        
        total = len(df)
        helpful = len(df[df['rating'] == 'up'])
        not_helpful = len(df[df['rating'] == 'down'])
        helpful_pct = (helpful / total * 100) if total > 0 else 0
        
        # Get last 10 entries
        recent = df.tail(10).to_dict('records')
        
        return {
            "total_questions": total,
            "helpful_count": helpful,
            "not_helpful_count": not_helpful,
            "helpful_percentage": helpful_pct,
            "recent_feedback": recent
        }
    except Exception as e:
        print(f"Error loading feedback: {e}")
        return {
            "total_questions": 0,
            "helpful_count": 0,
            "not_helpful_count": 0,
            "helpful_percentage": 0,
            "recent_feedback": []
        }
