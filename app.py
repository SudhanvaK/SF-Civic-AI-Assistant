"""
Civic AI Assistant - Portfolio Prototype
A RAG-based assistant for querying civic inspection data

This Streamlit application provides a professional interface for government staff
to query restaurant inspection data using natural language. It demonstrates:
- Hybrid search (semantic + keyword)
- Geographic filtering (neighborhood, district)
- Transparency features (retrieval details, relevance scores)
- Feedback logging and analytics
- Responsible AI disclaimers

Tech Stack: Python, Streamlit, LangChain, OpenAI GPT-4.1-mini, FAISS
"""

import streamlit as st
import pandas as pd
from datetime import datetime
from rag_pipeline import ask_civic_assistant, get_civic_dataframe
from feedback import log_feedback, get_feedback_stats
from pathlib import Path

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Civic AI Assistant",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_dataset_date_range():
    """
    Get the date range from the dataset for display in UI.
    
    Parses inspection_date column and returns human-readable date range.
    Used to show data coverage to users (e.g., "January 01, 2025 to July 31, 2025").
    
    Returns:
        str: Formatted date range or error message
    """
    try:
        df = get_civic_dataframe()
        if 'inspection_date' in df.columns:
            # Parse dates and get range
            dates = pd.to_datetime(df['inspection_date'], errors='coerce')
            min_date = dates.min().strftime('%B %d, %Y') if pd.notna(dates.min()) else 'N/A'
            max_date = dates.max().strftime('%B %d, %Y') if pd.notna(dates.max()) else 'N/A'
            return f"{min_date} to {max_date}"
        return "Date information not available"
    except:
        return "Date information not available"


def get_unique_neighborhoods():
    """
    Extract unique neighborhood values from dataset for filter dropdown.
    
    Returns:
        list: ['All'] + sorted list of neighborhood names
    """
    try:
        df = get_civic_dataframe()
        if 'analysis_neighborhood' in df.columns:
            neighborhoods = df['analysis_neighborhood'].dropna().unique().tolist()
            return ['All'] + sorted(neighborhoods)
        return ['All']
    except:
        return ['All']


def get_unique_districts():
    """
    Extract unique district values from dataset for filter dropdown.
    
    Returns:
        list: ['All'] + sorted list of district numbers (as strings)
    """
    try:
        df = get_civic_dataframe()
        if 'district' in df.columns:
            districts = df['district'].dropna().unique().tolist()
            return ['All'] + sorted([str(d) for d in districts])
        return ['All']
    except:
        return ['All']


def format_score_badge(score: float) -> str:
    """
    Format relevance score as colored badge for UI display.
    
    Categorizes similarity scores into High/Medium/Low bands with color-coded emojis.
    This helps users quickly assess document relevance without interpreting raw scores.
    
    Thresholds:
    - High (🟢): >= 0.8 (very relevant)
    - Medium (🟡): 0.6-0.8 (moderately relevant)
    - Low (🔴): < 0.6 (potentially less relevant)
    
    Args:
        score: Normalized similarity score (0.0 to 1.0)
    
    Returns:
        str: Formatted badge string (e.g., "🟢 **High** (0.85)")
    """
    if score >= 0.8:
        return f"🟢 **High** ({score:.2f})"
    elif score >= 0.6:
        return f"🟡 **Medium** ({score:.2f})"
    else:
        return f"🔴 **Low** ({score:.2f})"


def format_answer(answer: str) -> str:
    """
    Clean and format LLM-generated answer for display.
    
    Ensures proper spacing and formatting for markdown rendering in Streamlit.
    
    Args:
        answer: Raw answer text from LLM
    
    Returns:
        str: Formatted answer with consistent spacing
    """
    """Format answer with better markdown styling"""
    # Basic formatting improvements
    lines = answer.split('\n')
    formatted_lines = []
    
    for line in lines:
        # Bold numbers that look like counts or statistics
        import re
        line = re.sub(r'\b(\d+)\b', r'**\1**', line)
        
        # Make DOC citations more prominent
        line = re.sub(r'\[DOC (\d+)\]', r'**[DOC \1]**', line)
        
        formatted_lines.append(line)
    
    return '\n'.join(formatted_lines)


# ============================================================================
# SIDEBAR - NAVIGATION
# ============================================================================

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Ask Questions", "📊 Admin & Analytics"],
    label_visibility="visible"
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
### About This Prototype
This is an experimental RAG-based assistant for querying **San Francisco Restaurant Inspection Data**.

**Features:**
- Hybrid semantic + keyword search
- Intelligent query routing
- Filter by neighborhood/district
- Transparent retrieval metrics

**Tech Stack:**
- Python + Streamlit
- LangChain + OpenAI
- FAISS vector search
- BM25 keyword matching
""")

# ============================================================================
# PAGE 1: MAIN Q&A INTERFACE
# ============================================================================

if page == "🏠 Ask Questions":
    
    # Header
    st.title("🏛️ Civic AI Assistant")
    st.caption("**Prototype:** AI-powered assistant for San Francisco Restaurant Inspection Data")
    
    # Responsible AI expandable section
    with st.expander("⚠️ Responsible AI & Limitations"):
        st.markdown("""
        **Please read before using:**
        
        - **Prototype Status:** This is an experimental system designed to demonstrate AI capabilities for civic data analysis.
        
        - **Data Limitations:** Answers are based solely on the provided inspection dataset, which may be incomplete, outdated, or contain errors.
        
        - **Not Official Guidance:** This tool should **not** be used as an official or legal source of information. Always verify critical information through official channels.
        
        - **AI Behavior:** The system may:
            - Miss relevant information if it's not in the retrieved documents
            - Provide incomplete answers when data is insufficient
            - Generate responses that sound confident even when uncertain
        
        - **Privacy:** Do not enter personally identifiable information (PII) or sensitive data.
        
        - **Feedback Welcome:** Please use the 👍/👎 buttons to help improve the system.
        
        **For official information, contact:** [SF Department of Public Health](https://www.sfdph.org/)
        """)
    
    st.markdown("---")
    
    # ========================================================================
    # FILTERS SECTION
    # ========================================================================
    
    st.subheader("🔍 Filter Data (Optional)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        neighborhood_filter = st.selectbox(
            "Neighborhood",
            options=get_unique_neighborhoods(),
            index=0,
            help="Filter results by neighborhood (default: All)"
        )
    
    with col2:
        district_filter = st.selectbox(
            "District",
            options=get_unique_districts(),
            index=0,
            help="Filter results by district number (default: All)"
        )
    
    # Show active filters
    active_filters = []
    if neighborhood_filter and neighborhood_filter != 'All':
        active_filters.append(f"Neighborhood: {neighborhood_filter}")
    if district_filter and district_filter != 'All':
        active_filters.append(f"District: {district_filter}")
    
    if active_filters:
        st.info(f"🎯 Active filters: {', '.join(active_filters)}")
    
    st.markdown("---")
    
    # ========================================================================
    # QUESTION INPUT
    # ========================================================================
    
    st.subheader("💬 Ask a Question")
    
    # Dataset metadata
    date_range = get_dataset_date_range()
    st.caption(f"📅 **Data coverage:** {date_range}")
    
    # Add custom CSS to highlight the text input and button
    st.markdown("""
        <style>
        /* Make text input more prominent */
        .stTextInput > div > div > input {
            border: 2px solid #1f77b4 !important;
            border-radius: 8px !important;
            padding: 12px !important;
            font-size: 16px !important;
            background-color: #f0f8ff !important;
        }
        .stTextInput > div > div > input:focus {
            border: 2px solid #0066cc !important;
            box-shadow: 0 0 8px rgba(31, 119, 180, 0.3) !important;
        }
        
        /* Make primary button more prominent with blue color */
        .stButton > button[kind="primary"] {
            background-color: #1f77b4 !important;
            color: white !important;
            border: none !important;
            padding: 12px 24px !important;
            font-size: 16px !important;
            font-weight: 600 !important;
            border-radius: 8px !important;
            transition: all 0.3s ease !important;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #0066cc !important;
            box-shadow: 0 4px 12px rgba(31, 119, 180, 0.4) !important;
            transform: translateY(-1px) !important;
        }
        </style>
    """, unsafe_allow_html=True)
    
    question = st.text_input(
        "Enter your question:",
        placeholder="e.g., What violations were found at 24 Willie Mays Plaza?",
        label_visibility="collapsed"
    )
    
    # Example questions
    with st.expander("💡 Example Questions"):
        st.markdown("""
        - **Specific locations:** "What violations were found at 24 Willie Mays Plaza?"
        - **Trends:** "Why do restaurants fail health inspections?"
        - **Aggregations:** "Who are the different inspectors?"
        - **Analysis:** "Which neighborhood has the most violations?"
        """)
    
    # ========================================================================
    # PROCESS QUERY
    # ========================================================================
    
    if st.button("Get Answer", type="primary", use_container_width=True):
        if question.strip():
            
            with st.spinner("🔍 Searching data and generating answer..."):
                try:
                    # Build filters dict
                    filters = {}
                    if neighborhood_filter and neighborhood_filter != 'All':
                        filters['neighborhood'] = neighborhood_filter
                    if district_filter and district_filter != 'All':
                        filters['district'] = district_filter
                    
                    # Call RAG pipeline
                    result = ask_civic_assistant(question.strip(), filters=filters if filters else None)
                    
                    answer = result["answer"]
                    docs = result.get("docs", [])
                    scores = result.get("scores", [])
                    retrieval_method = result.get("retrieval_method", "unknown")
                    num_docs = result.get("num_docs", len(docs))
                    
                    # ============================================================
                    # ANSWER SECTION
                    # ============================================================
                    
                    st.markdown("---")
                    st.subheader("💡 Answer")
                    
                    # Format and display answer
                    formatted_answer = format_answer(answer)
                    st.markdown(formatted_answer)
                    
                    # Experimental warning
                    st.caption("⚠️ *Experimental prototype – answers are based on available data and may be incomplete.*")
                    
                    st.markdown("---")
                    
                    # ============================================================
                    # TRANSPARENCY: "WHY THIS ANSWER?" SECTION
                    # ============================================================
                    
                    st.subheader("🔎 Why This Answer?")
                    
                    st.markdown(f"""
                    **Retrieval Details:**
                    - **Documents Retrieved:** {num_docs} documents
                    - **Retrieval Method:** {retrieval_method.capitalize()} search (semantic similarity + keyword matching via FAISS & BM25)
                    - **Data Source:** San Francisco Restaurant Inspection Records
                    """)
                    
                    if docs:
                        # Identify which documents were most relevant
                        if scores and len(scores) > 0:
                            top_n = min(3, len(docs))
                            top_doc_nums = [i+1 for i in range(top_n)]
                            st.markdown(f"**Most Relevant Documents:** DOC {', DOC '.join(map(str, top_doc_nums))}")
                        
                        st.markdown("""
                        The answer above was generated by:
                        1. Searching the vector database for semantically similar inspection records
                        2. Applying keyword matching (BM25) for exact terms
                        3. Combining results using adaptive hybrid ranking
                        4. Feeding top documents to GPT-4.1-mini for synthesis
                        """)
                    
                    st.markdown("---")
                    
                    # ============================================================
                    # FEEDBACK BUTTONS
                    # ============================================================
                    
                    st.subheader("📣 Was this helpful?")
                    
                    col1, col2, col3 = st.columns([1, 1, 3])
                    
                    with col1:
                        if st.button("👍 Helpful", key="thumbs_up"):
                            log_feedback(question, answer, "up", "", num_docs)
                            st.success("Thanks for your feedback!")
                    
                    with col2:
                        if st.button("👎 Not Helpful", key="thumbs_down"):
                            log_feedback(question, answer, "down", "", num_docs)
                            st.warning("Feedback recorded. We'll work to improve!")
                    
                    st.markdown("---")
                    
                    # ============================================================
                    # CONTEXT & SOURCES SECTION
                    # ============================================================
                    
                    st.subheader("📚 Context & Sources")
                    st.caption(f"Showing {len(docs)} retrieved documents")
                    
                    for i, doc in enumerate(docs, start=1):
                        # Get score for this document
                        score = scores[i-1] if i-1 < len(scores) else 0.0
                        score_badge = format_score_badge(score)
                        
                        with st.expander(f"📄 DOC {i} | Relevance: {score_badge}"):
                            st.markdown("**Document Content:**")
                            st.text(doc.page_content)
                            
                            if doc.metadata:
                                st.markdown("**Metadata:**")
                                st.json(doc.metadata)
                
                except Exception as e:
                    st.error(f"❌ An error occurred: {str(e)}")
                    st.info("Please try rephrasing your question or contact support if the issue persists.")
                    st.exception(e)  # Show full traceback in development
        else:
            st.warning("⚠️ Please enter a question.")

# ============================================================================
# PAGE 2: ADMIN & ANALYTICS
# ============================================================================

elif page == "📊 Admin & Analytics":
    
    st.title("📊 Admin & Analytics")
    st.caption("Feedback analytics and system usage")
    
    st.markdown("---")
    
    # Get feedback statistics
    stats = get_feedback_stats()
    
    # Display metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Questions", stats['total_questions'])
    
    with col2:
        st.metric("Helpful (👍)", stats['helpful_count'])
    
    with col3:
        st.metric("Not Helpful (👎)", stats['not_helpful_count'])
    
    with col4:
        st.metric("Success Rate", f"{stats['helpful_percentage']:.1f}%")
    
    st.markdown("---")
    
    # Recent feedback table
    st.subheader("📋 Recent Feedback (Last 10)")
    
    if stats['recent_feedback']:
        df = pd.DataFrame(stats['recent_feedback'])
        
        # Format for display
        display_df = df[['timestamp', 'question', 'rating', 'num_docs']].copy()
        display_df.columns = ['Timestamp', 'Question', 'Rating', 'Docs Retrieved']
        
        # Convert timestamp to readable format
        display_df['Timestamp'] = pd.to_datetime(display_df['Timestamp']).dt.strftime('%Y-%m-%d %H:%M')
        
        # Show table
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        
        # Download option
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download Full Feedback Log",
            data=csv,
            file_name=f"feedback_log_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )
    else:
        st.info("No feedback data available yet. Feedback will appear here after users interact with the system.")
    
    st.markdown("---")
    
    # System information
    st.subheader("⚙️ System Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **RAG Pipeline:**
        - Embedding Model: text-embedding-3-small
        - LLM Model: gpt-4.1-mini
        - Vector Store: FAISS
        - Keyword Search: BM25
        """)
    
    with col2:
        st.markdown("""
        **Configuration:**
        - Default TOP_K: 10 documents
        - Chunk Size: 800 characters
        - Chunk Overlap: 200 characters
        - Hybrid Search: Enabled
        """)

