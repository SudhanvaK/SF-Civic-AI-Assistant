"""
Handles aggregation queries that require analyzing the entire dataset
rather than semantic search over chunks.
"""

import re
import pandas as pd
from typing import Dict, Any, Optional
from app_config import DATA_RAW


def load_full_dataframe() -> pd.DataFrame:
    """Load the complete civic data CSV."""
    return pd.read_csv(DATA_RAW)


def is_aggregation_query(question: str) -> bool:
    """
    Detect if a question is asking for aggregation/listing data.
    
    Patterns detected:
    - "list all X"
    - "how many X"
    - "what are the different X"
    - "show me all X"
    - "count of X"
    - "unique X"
    """
    question_lower = question.lower()
    
    aggregation_patterns = [
        r'\b(list|show|give me|what are|name|display)\s+(all|the)\s+\w+',
        r'\bhow many\b',
        r'\bcount of\b',
        r'\bunique\b',
        r'\bdifferent\s+\w+',
        r'\ball\s+(of\s+)?the\s+\w+',
        r'\bwho are\b',
        r'\bwhat\s+(are\s+)?the\s+different\b',
    ]
    
    return any(re.search(pattern, question_lower) for pattern in aggregation_patterns)


def detect_field_from_question(question: str) -> Optional[str]:
    """
    Detect which field the user is asking about.
    
    Supported fields:
    - inspector
    - district
    - analysis_neighborhood
    - facility_rating_status
    - permit_type
    - inspection_type
    """
    question_lower = question.lower()
    
    field_keywords = {
        'inspector': ['inspector', 'inspectors', 'who inspected', 'who performed'],
        'district': ['district', 'districts'],
        'subdistrict': ['subdistrict', 'subdistricts', 'sub district', 'sub-district'],
        'analysis_neighborhood': ['neighborhood', 'neighborhoods', 'area', 'areas'],
        'facility_rating_status': ['status', 'statuses', 'facility status', 'rating', 'pass', 'fail'],
        'permit_type': ['permit type', 'permit types', 'type of permit'],
        'inspection_type': ['inspection type', 'inspection types', 'type of inspection'],
        'supervisor_district': ['supervisor district', 'supervisor districts'],
        'dba': ['business', 'businesses', 'establishment', 'establishments', 'restaurant', 'restaurants'],
    }
    
    for field, keywords in field_keywords.items():
        if any(keyword in question_lower for keyword in keywords):
            return field
    
    return None


def handle_aggregation_query(question: str, filters: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """
    Handle aggregation queries by directly querying the DataFrame.
    
    Args:
        question: The user's question
        filters: Optional filters to apply (e.g., {'neighborhood': 'Mission Bay', 'district': '6'})
    
    Returns:
        Dict with 'answer' and 'docs' (empty list for aggregation queries)
        None if not an aggregation query
    """
    if not is_aggregation_query(question):
        return None
    
    df = load_full_dataframe()
    
    # Track active filters for the answer
    active_filter_text = []
    
    # Apply filters if provided
    if filters:
        if 'neighborhood' in filters and filters['neighborhood'] and filters['neighborhood'] != 'All':
            if 'analysis_neighborhood' in df.columns:
                df = df[df['analysis_neighborhood'] == filters['neighborhood']]
                active_filter_text.append(f"Neighborhood: {filters['neighborhood']}")
        
        if 'district' in filters and filters['district'] and filters['district'] != 'All':
            if 'district' in df.columns:
                df = df[df['district'].astype(str) == str(filters['district'])]
                active_filter_text.append(f"District: {filters['district']}")
    
    # Build filter context for answer
    filter_context = ""
    if active_filter_text:
        filter_context = f"\n\n🎯 **Active Filters:** {', '.join(active_filter_text)}"
    
    # Special case: "how many restaurants/businesses" - count unique businesses
    question_lower = question.lower()
    if re.search(r'\bhow many\b.*(restaurant|business|establishment|location|place)', question_lower):
        if 'dba' in df.columns:
            total_records = len(df)
            unique_businesses = df['dba'].nunique()
            answer = f"There are **{unique_businesses}** unique restaurants/businesses with a total of **{total_records}** inspection records.{filter_context}"
            return {
                "answer": answer,
                "docs": []
            }
    
    field = detect_field_from_question(question)
    
    if not field:
        return None
    
    if field not in df.columns:
        return {
            "answer": f"Sorry, the field '{field}' is not available in the dataset.",
            "docs": []
        }
    
    # Handle "how many" questions for specific fields
    if re.search(r'\bhow many\b', question_lower):
        count = df[field].nunique()
        answer = f"There are **{count}** unique {field}s in the dataset.{filter_context}"
        return {
            "answer": answer,
            "docs": []
        }
    
    # Handle "list all" or "what are" questions
    unique_values = df[field].dropna().unique()
    value_counts = df[field].value_counts()
    
    # Format the answer
    answer_parts = []
    
    # Add filter context at the top if filters are active
    if active_filter_text:
        answer_parts.append(f"🎯 **Active Filters:** {', '.join(active_filter_text)}\n")
    
    answer_parts.extend([
        f"Here are all the {field}s in the dataset:\n",
        f"**Total: {len(unique_values)} unique {field}s**\n"
    ])
    
    # Sort by count (most frequent first) and show with counts
    answer_parts.append("\n**List with counts:**\n")
    for value, count in value_counts.head(50).items():  # Limit to top 50
        answer_parts.append(f"- **{value}**: {count} records")
    
    if len(value_counts) > 50:
        remaining = len(value_counts) - 50
        answer_parts.append(f"\n... and {remaining} more with fewer records.")
    
    return {
        "answer": "\n".join(answer_parts),
        "docs": []
    }


def handle_count_by_field(field1: str, field2: str, df: pd.DataFrame) -> str:
    """
    Handle questions like "how many inspections per inspector"
    """
    counts = df.groupby(field1)[field2].count().sort_values(ascending=False)
    
    answer_parts = [
        f"**Count of {field2} by {field1}:**\n"
    ]
    
    for name, count in counts.head(20).items():
        answer_parts.append(f"- **{name}**: {count}")
    
    if len(counts) > 20:
        remaining = len(counts) - 20
        answer_parts.append(f"\n... and {remaining} more.")
    
    return "\n".join(answer_parts)


def get_field_statistics(field: str, df: pd.DataFrame) -> str:
    """
    Get statistics about a specific field.
    """
    stats = {
        "Total records": len(df),
        "Unique values": df[field].nunique(),
        "Non-null values": df[field].notna().sum(),
        "Null values": df[field].isna().sum(),
    }
    
    answer_parts = [f"**Statistics for '{field}':**\n"]
    for key, value in stats.items():
        answer_parts.append(f"- {key}: {value}")
    
    return "\n".join(answer_parts)
