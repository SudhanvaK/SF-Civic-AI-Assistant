"""
Hybrid Search: Combines semantic (vector) search with keyword (BM25) search
for more robust retrieval across different query types.
"""

import re
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from rank_bm25 import BM25Okapi
from langchain.schema import Document


class HybridSearcher:
    """
    Combines semantic and keyword search with adaptive weighting
    """
    
    def __init__(self, vectorstore, all_documents: List[Document]):
        """
        Initialize hybrid searcher
        
        Args:
            vectorstore: FAISS or other vector store
            all_documents: Complete list of documents for BM25 indexing
        """
        self.vectorstore = vectorstore
        self.all_documents = all_documents
        
        # Build BM25 index
        print(f"Building BM25 index for {len(all_documents)} documents...")
        tokenized_corpus = [self._tokenize(doc.page_content) for doc in all_documents]
        self.bm25 = BM25Okapi(tokenized_corpus)
        print("BM25 index built successfully!")
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization for BM25"""
        # Lowercase and split on whitespace and punctuation
        text = text.lower()
        # Keep alphanumeric and important chars like & (for addresses like "3RD & KING")
        tokens = re.findall(r'[\w&]+', text)
        return tokens
    
    def _normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        """Normalize scores to 0-1 range"""
        if len(scores) == 0 or np.max(scores) == 0:
            return scores
        return (scores - np.min(scores)) / (np.max(scores) - np.min(scores) + 1e-10)
    
    def search(
        self, 
        query: str, 
        k: int = 10, 
        alpha: float = 0.5,
        semantic_k_multiplier: int = 3
    ) -> List[Document]:
        """
        Hybrid search combining semantic and keyword approaches
        
        Args:
            query: Search query
            k: Number of final results to return
            alpha: Weight for semantic search (0=pure BM25, 1=pure semantic)
            semantic_k_multiplier: Retrieve k*multiplier docs from semantic search
        
        Returns:
            Top k documents based on combined scores
        """
        # 1. Get semantic search results
        semantic_results = self.vectorstore.similarity_search_with_score(
            query, 
            k=k * semantic_k_multiplier
        )
        
        # Extract documents and scores
        semantic_docs = [doc for doc, _ in semantic_results]
        semantic_scores = np.array([1 / (1 + score) for _, score in semantic_results])  # Convert distance to similarity
        
        # 2. Get BM25 scores for ALL documents
        query_tokens = self._tokenize(query)
        bm25_scores = self.bm25.get_scores(query_tokens)
        
        # 3. Create mapping of document content to scores
        doc_to_semantic_score = {}
        for doc, score in zip(semantic_docs, semantic_scores):
            doc_id = doc.metadata.get('source_row', doc.page_content[:100])
            doc_to_semantic_score[doc_id] = score
        
        doc_to_bm25_score = {}
        for idx, score in enumerate(bm25_scores):
            doc_id = self.all_documents[idx].metadata.get('source_row', 
                                                          self.all_documents[idx].page_content[:100])
            doc_to_bm25_score[doc_id] = score
        
        # 4. Get all unique documents from both searches
        all_doc_ids = set(list(doc_to_semantic_score.keys()) + list(doc_to_bm25_score.keys()))
        
        # 5. Normalize scores
        semantic_score_array = np.array([doc_to_semantic_score.get(did, 0) for did in all_doc_ids])
        bm25_score_array = np.array([doc_to_bm25_score.get(did, 0) for did in all_doc_ids])
        
        semantic_normalized = self._normalize_scores(semantic_score_array)
        bm25_normalized = self._normalize_scores(bm25_score_array)
        
        # 6. Combine scores with alpha weighting
        combined_scores = alpha * semantic_normalized + (1 - alpha) * bm25_normalized
        
        # 7. Create document-score pairs
        doc_id_to_doc = {}
        for doc in semantic_docs:
            doc_id = doc.metadata.get('source_row', doc.page_content[:100])
            doc_id_to_doc[doc_id] = doc
        for doc in self.all_documents:
            doc_id = doc.metadata.get('source_row', doc.page_content[:100])
            if doc_id not in doc_id_to_doc:
                doc_id_to_doc[doc_id] = doc
        
        doc_score_pairs = [
            (doc_id_to_doc[doc_id], score) 
            for doc_id, score in zip(all_doc_ids, combined_scores)
            if doc_id in doc_id_to_doc
        ]
        
        # 8. Sort by combined score and return top k
        doc_score_pairs.sort(key=lambda x: x[1], reverse=True)
        
        return [doc for doc, _ in doc_score_pairs[:k]]
    
    def adaptive_search(self, query: str, k: int = 10) -> List[Document]:
        """
        Automatically determine optimal alpha based on query characteristics
        
        Args:
            query: Search query
            k: Number of results to return
        
        Returns:
            Top k documents with adaptive weighting
        """
        # Detect query characteristics
        has_exact_terms = self._has_exact_match_terms(query)
        is_semantic_query = self._is_semantic_query(query)
        
        # Adaptive alpha selection
        if has_exact_terms and not is_semantic_query:
            # Favor keyword search for exact matches (addresses, IDs, names)
            alpha = 0.3
        elif is_semantic_query and not has_exact_terms:
            # Favor semantic search for conceptual queries
            alpha = 0.8
        else:
            # Balanced approach
            alpha = 0.5
        
        print(f"[Hybrid Search] Query: '{query[:50]}...' | Alpha: {alpha:.2f} "
              f"({'keyword-focused' if alpha < 0.5 else 'semantic-focused' if alpha > 0.5 else 'balanced'})")
        
        return self.search(query, k=k, alpha=alpha)
    
    def _has_exact_match_terms(self, query: str) -> bool:
        """Detect if query contains exact match terms (addresses, IDs, etc.)"""
        query_lower = query.lower()
        
        # Address patterns
        address_patterns = [
            r'\d+\s+(st|street|ave|avenue|blvd|boulevard|rd|road)',
            r'\b\w+\s+&\s+\w+\b',  # X & Y (like "3RD & KING")
            r'\d{1,5}\s+\w+',  # Number followed by word (street numbers)
        ]
        
        for pattern in address_patterns:
            if re.search(pattern, query_lower):
                return True
        
        # ID/Number patterns
        if re.search(r'\b(permit|id|number|#)\s*\w+', query_lower):
            return True
        
        # Specific names (capitalized words)
        if re.search(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b', query):
            return True
        
        return False
    
    def _is_semantic_query(self, query: str) -> bool:
        """Detect if query is semantic/conceptual"""
        query_lower = query.lower()
        
        semantic_keywords = [
            'why', 'how', 'explain', 'describe', 'what causes',
            'reason', 'because', 'trend', 'pattern', 'common',
            'analysis', 'understand', 'tell me about'
        ]
        
        return any(kw in query_lower for kw in semantic_keywords)


def extract_entities(query: str) -> Dict[str, Any]:
    """
    Extract entities from query (addresses, dates, IDs, etc.)
    
    Returns:
        Dict with extracted entities
    """
    entities = {}
    
    # Extract addresses
    address_match = re.search(
        r'(\d+\s+[\w\s&]+(?:ST|STREET|AVE|AVENUE|BLVD|BOULEVARD|RD|ROAD))',
        query,
        re.IGNORECASE
    )
    if address_match:
        entities['address'] = address_match.group(1).strip()
    
    # Extract dates
    date_patterns = [
        r'\b(202[0-9])\b',  # Year
        r'\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}',
        r'\b\d{1,2}/\d{1,2}/\d{2,4}\b',
    ]
    for pattern in date_patterns:
        date_match = re.search(pattern, query, re.IGNORECASE)
        if date_match:
            entities['date'] = date_match.group(0)
            break
    
    # Extract permit numbers
    permit_match = re.search(r'permit\s*#?\s*(\w+)', query, re.IGNORECASE)
    if permit_match:
        entities['permit_number'] = permit_match.group(1)
    
    # Extract names (capitalized words, 2+ words)
    name_match = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b', query)
    if name_match:
        entities['names'] = name_match
    
    return entities


def determine_optimal_k(query: str, default_k: int = 10) -> int:
    """
    Determine optimal number of documents to retrieve based on query complexity
    
    Args:
        query: Search query
        default_k: Default k value
    
    Returns:
        Optimal k value
    """
    query_lower = query.lower()
    
    # Aggregation queries - handled separately, but if they slip through
    if any(kw in query_lower for kw in ['list all', 'how many', 'count']):
        return 50
    
    # Complex analysis queries
    if any(kw in query_lower for kw in ['analyze', 'trend', 'pattern', 'compare']):
        return 25
    
    # Multi-part questions
    question_parts = len(re.split(r'[;,]|\sand\s|\sor\s', query_lower))
    if question_parts > 2:
        return 20
    
    # Simple factual questions
    if any(query_lower.startswith(kw) for kw in ['who ', 'when ', 'where ']):
        return 5
    
    # Default
    return default_k
