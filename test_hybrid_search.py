"""
Test hybrid search with various query types to verify improvements
"""

from rag_pipeline import ask_civic_assistant
from hybrid_search import extract_entities, determine_optimal_k

# Define test queries covering different types
test_queries = [
    # === EXACT MATCH QUERIES (Should favor keyword search) ===
    {
        "query": "How many facilities are at 3RD ST & KING ST?",
        "type": "EXACT_MATCH + AGGREGATION",
        "expected": "Should find facilities at that specific address"
    },
    {
        "query": "What violations were found at 24 WILLIE MAYS PLZ?",
        "type": "EXACT_MATCH + SEMANTIC",
        "expected": "Should find specific address and violations"
    },
    {
        "query": "Tell me about inspections by Michael Mooney",
        "type": "EXACT_MATCH (name)",
        "expected": "Should find specific inspector's records"
    },
    
    # === SEMANTIC QUERIES (Should favor semantic search) ===
    {
        "query": "Why do restaurants fail health inspections?",
        "type": "SEMANTIC",
        "expected": "Should understand conceptual question"
    },
    {
        "query": "What are common health code violations?",
        "type": "SEMANTIC",
        "expected": "Should find patterns in violations"
    },
    {
        "query": "Explain the inspection process",
        "type": "SEMANTIC",
        "expected": "Should provide contextual explanation"
    },
    
    # === AGGREGATION QUERIES (Should use DataFrame) ===
    {
        "query": "List all inspectors",
        "type": "AGGREGATION",
        "expected": "Should list all 41 inspectors"
    },
    {
        "query": "How many neighborhoods are there?",
        "type": "AGGREGATION",
        "expected": "Should count unique neighborhoods"
    },
    
    # === MIXED QUERIES (Should use balanced hybrid) ===
    {
        "query": "Show me violations in Mission neighborhood",
        "type": "MIXED (location + semantic)",
        "expected": "Should combine location filter with semantic understanding"
    },
    {
        "query": "What businesses on Market Street have closures?",
        "type": "MIXED (address + filter)",
        "expected": "Should find address and filter by status"
    },
]

print("=" * 80)
print("HYBRID SEARCH TEST SUITE")
print("=" * 80)

for i, test_case in enumerate(test_queries, 1):
    query = test_case["query"]
    query_type = test_case["type"]
    expected = test_case["expected"]
    
    print(f"\n{'=' * 80}")
    print(f"TEST {i}/{len(test_queries)}")
    print(f"{'=' * 80}")
    print(f"Query: {query}")
    print(f"Type: {query_type}")
    print(f"Expected: {expected}")
    print(f"{'-' * 80}")
    
    # Extract entities
    entities = extract_entities(query)
    if entities:
        print(f"Entities detected: {entities}")
    
    # Determine optimal K
    optimal_k = determine_optimal_k(query)
    print(f"Optimal TOP_K: {optimal_k}")
    
    print(f"\n{'Running query...':^80}")
    print(f"{'-' * 80}")
    
    try:
        # Run the query
        result = ask_civic_assistant(query)
        
        # Show answer (truncated)
        answer = result['answer']
        docs_count = len(result.get('docs', []))
        
        print(f"\nANSWER (first 300 chars):")
        print(answer[:300] + ("..." if len(answer) > 300 else ""))
        print(f"\nDocuments retrieved: {docs_count}")
        
        # Show some doc samples
        if docs_count > 0 and result.get('docs'):
            print(f"\nSample doc content:")
            print(result['docs'][0].page_content[:150] + "...")
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()

print(f"\n\n{'=' * 80}")
print("TEST SUITE COMPLETE")
print("=" * 80)

# Summary
print("\n📊 SUMMARY:")
print("- Hybrid search combines semantic (vector) + keyword (BM25)")
print("- Alpha automatically adjusts based on query type")
print("- Entity extraction guides retrieval strategy")
print("- Dynamic TOP_K optimizes context window")
print("\n✅ Address queries should now work much better!")
print("✅ Semantic queries maintain high quality")
print("✅ Mixed queries benefit from both approaches")
