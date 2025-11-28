"""
RAG Pipeline Module - Core orchestration for Retrieval-Augmented Generation

This module coordinates the entire RAG workflow:
1. Vector store management (FAISS)
2. Query routing (aggregation vs semantic/keyword search)
3. Hybrid search (semantic + BM25 keyword)
4. Geographic filtering (neighborhood, district)
5. LLM-based answer generation with context
6. Relevance score tracking and transparency

Key functions:
- ask_civic_assistant: Main entry point for Q&A with optional filters
- retrieve_context: Performs hybrid search and returns docs + scores
- generate_answer: Uses LLM to generate answers from retrieved context
"""

from typing import Dict, Any, List, Optional, Tuple
from langchain_openai import ChatOpenAI
from langchain.schema import AIMessage, HumanMessage, SystemMessage, Document
from app_config import LLM_MODEL, OPENAI_API_KEY, TOP_K
from ingestion import build_or_load_vectorstore, load_civic_dataframe
from aggregation_handler import handle_aggregation_query
from hybrid_search import HybridSearcher, determine_optimal_k, extract_entities
import pandas as pd

# Global caches for expensive operations
_vectorstore = None      # FAISS vector store (loads ~17MB index)
_hybrid_searcher = None  # Hybrid searcher with BM25 index
_civic_df = None         # Full civic DataFrame (999 rows)

def get_civic_dataframe():
    """Load and cache the civic dataframe for filtering"""
    global _civic_df
    if _civic_df is None:
        _civic_df = load_civic_dataframe()
    return _civic_df


def get_vectorstore():
    """Get or initialize the vector store"""
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = build_or_load_vectorstore()
    return _vectorstore


def get_hybrid_searcher():
    """
    Initialize hybrid searcher (combines semantic + BM25 keyword search)
    """
    global _hybrid_searcher
    if _hybrid_searcher is None:
        print("Initializing hybrid search engine...")
        vs = get_vectorstore()
        
        # Get all documents for BM25 indexing
        from ingestion import load_civic_dataframe, df_to_documents, chunk_documents
        df = load_civic_dataframe()
        docs = df_to_documents(df)
        all_chunks = chunk_documents(docs)
        
        _hybrid_searcher = HybridSearcher(vs, all_chunks)
        print("Hybrid search engine ready!")
    
    return _hybrid_searcher

def retrieve_context(query: str, use_hybrid: bool = True, filters: Optional[Dict[str, Any]] = None) -> Tuple[List[Document], List[float]]:
    """
    Retrieve relevant documents using hybrid search with optional filtering
    
    Args:
        query: Search query
        use_hybrid: If True, use hybrid search; if False, use pure semantic
        filters: Optional dict with keys like 'neighborhood', 'district', etc.
    
    Returns:
        Tuple of (documents, scores)
    """
    if use_hybrid:
        # Use hybrid search with adaptive alpha
        searcher = get_hybrid_searcher()
        optimal_k = determine_optimal_k(query, default_k=TOP_K)
        
        # Apply filters if provided
        if filters:
            # Filter documents before search
            filtered_chunks = _apply_filters_to_chunks(searcher.all_documents, filters)
            if filtered_chunks:
                # Create temporary searcher with filtered docs
                temp_searcher = HybridSearcher(get_vectorstore(), filtered_chunks)
                docs = temp_searcher.adaptive_search(query, k=optimal_k)
            else:
                docs = []  # No documents match filters
        else:
            docs = searcher.adaptive_search(query, k=optimal_k)
        
        # For hybrid search, we don't have raw scores, so use placeholder
        scores = [0.9 - (i * 0.05) for i in range(len(docs))]  # Simulated decreasing relevance
        
    else:
        # Fallback to pure semantic search with scores
        vs = get_vectorstore()
        optimal_k = determine_optimal_k(query, default_k=TOP_K)
        results = vs.similarity_search_with_score(query, k=optimal_k)
        
        # Convert distance scores to similarity scores (lower distance = higher similarity)
        docs = [doc for doc, _ in results]
        distances = [score for _, score in results]
        # Normalize: convert L2 distance to 0-1 similarity score
        max_dist = max(distances) if distances else 1.0
        scores = [1.0 - (dist / (max_dist + 0.1)) for dist in distances]
    
    return docs, scores


def _apply_filters_to_chunks(all_chunks: List[Document], filters: Dict[str, Any]) -> List[Document]:
    """
    Filter chunks based on metadata criteria
    
    Args:
        all_chunks: List of all document chunks
        filters: Dict with filter criteria (e.g., {'neighborhood': 'Mission Bay'})
    
    Returns:
        Filtered list of chunks
    """
    if not filters:
        return all_chunks
    
    # Get the source dataframe for filtering
    df = get_civic_dataframe()
    filtered_rows = df.copy()
    
    # Apply each filter
    if 'neighborhood' in filters and filters['neighborhood'] and filters['neighborhood'] != 'All':
        if 'analysis_neighborhood' in filtered_rows.columns:
            filtered_rows = filtered_rows[filtered_rows['analysis_neighborhood'] == filters['neighborhood']]
    
    if 'district' in filters and filters['district'] and filters['district'] != 'All':
        if 'district' in filtered_rows.columns:
            filtered_rows = filtered_rows[filtered_rows['district'].astype(str) == str(filters['district'])]
    
    # Get valid source row IDs
    valid_row_ids = set(filtered_rows.index.tolist())
    
    # Filter chunks by source_row metadata
    filtered_chunks = [
        chunk for chunk in all_chunks
        if chunk.metadata.get('source_row') in valid_row_ids
    ]
    
    return filtered_chunks

def build_system_prompt():
    return (
        "You are an assistant helping city staff interpret civic data. "
        "Use only the provided context. If unsure, say so. "
        "Be concise and cite DOC numbers."
    )

def generate_answer(question: str, docs: List[Document], scores: List[float]) -> Dict[str, Any]:
    """
    Generate answer using LLM with retrieved context
    
    Args:
        question: User's question
        docs: Retrieved documents
        scores: Relevance scores for each document
    
    Returns:
        Dict with answer, docs, scores, and metadata
    """
    context_text = "\n\n".join([f"[DOC {i+1}]\n{d.page_content}" for i, d in enumerate(docs)])

    messages = [
        SystemMessage(content=build_system_prompt()),
        HumanMessage(
            content=f"Context:\n{context_text}\n\nQuestion: {question}\nAnswer with citations."
        )
    ]

    llm = ChatOpenAI(api_key=OPENAI_API_KEY, model=LLM_MODEL, temperature=0.2)
    resp: AIMessage = llm.invoke(messages)

    return {
        "answer": resp.content,
        "docs": docs,
        "scores": scores,
        "retrieval_method": "hybrid" if len(docs) > 0 else "none",
        "num_docs": len(docs)
    }

def ask_civic_assistant(question: str, filters: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Main entry point for the civic assistant with intelligent routing
    
    1. Checks for aggregation queries (list all, how many)
    2. Uses hybrid search (semantic + keyword) for better retrieval
    3. Applies optional filters (neighborhood, district, etc.)
    4. Generates contextual answers with LLM
    
    Args:
        question: User's question
        filters: Optional filters (e.g., {'neighborhood': 'Mission Bay'})
    
    Returns:
        Dict with answer, docs, scores, and metadata
    """
    # First, check if this is an aggregation query (pass filters!)
    aggregation_result = handle_aggregation_query(question, filters=filters)
    if aggregation_result is not None:
        # Add missing fields for consistency
        aggregation_result.setdefault('scores', [])
        aggregation_result.setdefault('retrieval_method', 'aggregation')
        aggregation_result.setdefault('num_docs', len(aggregation_result.get('docs', [])))
        return aggregation_result
    
    # Extract entities for logging/debugging
    entities = extract_entities(question)
    if entities:
        print(f"[Entity Extraction] Found: {entities}")
    
    # Use hybrid search for retrieval with filters
    docs, scores = retrieve_context(question, use_hybrid=True, filters=filters)
    
    if not docs:
        return {
            "answer": "No relevant data found matching your criteria.",
            "docs": [],
            "scores": [],
            "retrieval_method": "hybrid",
            "num_docs": 0
        }
    
    return generate_answer(question, docs, scores)
