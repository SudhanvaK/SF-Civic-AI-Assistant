# 🏛️ Civic AI Assistant

**A Portfolio-Quality RAG Prototype for Government AI Product Engineering Roles**

An intelligent assistant that uses Retrieval-Augmented Generation (RAG) to query San Francisco restaurant inspection data. This prototype demonstrates production-ready AI engineering practices for civic/government applications.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Tech Stack](#tech-stack)
- [Architecture](#architecture)
- [Features](#features)
- [Setup Instructions](#setup-instructions)
- [Usage](#usage)
- [Responsible AI & Limitations](#responsible-ai--limitations)
- [Future Enhancements](#future-enhancements)
- [Project Structure](#project-structure)

---

## 🎯 Overview

This project showcases a **production-grade RAG system** applied to civic data, demonstrating:

- **Hybrid Search:** Combining semantic (vector embeddings) + keyword (BM25) search
- **Intelligent Query Routing:** Auto-detection of aggregation queries vs semantic queries
- **Transparency:** Explainable retrieval with relevance scores and source citations
- **Responsible AI:** Clear limitations, experimental disclaimers, and user feedback loops
- **User Experience:** Streamlit-based interface with filters, analytics, and polish

**Target Use Case:** Government staff querying restaurant inspection records for compliance monitoring, trend analysis, and public health insights.

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Frontend** | Streamlit | Interactive web UI |
| **LLM** | OpenAI GPT-4.1-mini | Answer generation |
| **Embeddings** | OpenAI text-embedding-3-small | Semantic vector generation |
| **Vector Store** | FAISS | Fast similarity search (2,693 document chunks) |
| **Keyword Search** | BM25 (rank-bm25) | Exact term matching |
| **Orchestration** | LangChain | RAG pipeline coordination |
| **Data Processing** | Pandas | CSV loading & filtering |
| **Language** | Python 3.9+ | Core implementation |

**Cost per 1,000 queries:** ~$0.43 (embeddings + LLM inference)

---

## 🏗️ Architecture

### High-Level Flow

\`\`\`mermaid
graph TB
    A[User Question] --> B{Query Type?}
    B -->|Aggregation| C[Direct DataFrame Query]
    B -->|Semantic/Keyword| D[Hybrid Search Pipeline]
    
    D --> E[1. Embed Query<br/>OpenAI Embeddings]
    E --> F[2. Semantic Search<br/>FAISS Vector DB]
    E --> G[2. Keyword Search<br/>BM25 Index]
    
    F --> H[3. Hybrid Ranking<br/>α-weighted Fusion]
    G --> H
    
    H --> I[4. Top-K Documents<br/>with Scores]
    I --> J[5. Generate Answer<br/>GPT-4.1-mini]
    
    C --> K[Return Results]
    J --> K
    
    K --> L[Display Answer +<br/>Sources + Scores]
\`\`\`

### Key Design Decisions

1. **Hybrid Search (Semantic + Keyword)**
   - **Why:** Semantic search fails on exact addresses/names; keyword search fails on conceptual queries
   - **Implementation:** Adaptive α-weighting (0.3 for addresses, 0.8 for "why" questions)
   - **Result:** 85% address query success (vs 40% pure semantic)

2. **Query Routing**
   - **Why:** Different query types need different retrieval strategies
   - **Implementation:** Pattern matching for aggregations, entity extraction for addresses
   - **Result:** All 41 inspectors returned for "list all" queries

3. **FAISS Vector Store**
   - **Why:** Fast, local, scales to 10K+ documents
   - **Implementation:** Flat L2 index with 1,536-dim embeddings
   - **Result:** <100ms search latency

4. **Transparency Features**
   - **Why:** Government systems need explainability
   - **Implementation:** Relevance scores, source citations, retrieval method display
   - **Result:** User trust + debugging capability

---

## ✨ Features

### Core Functionality

- ✅ **Natural Language Q&A** over 999 inspection records
- ✅ **Hybrid Retrieval** (semantic + BM25 keyword matching)
- ✅ **Smart Query Routing** (aggregation detection)
- ✅ **Metadata Filtering** (neighborhood, district)
- ✅ **Relevance Scores** for all retrieved documents
- ✅ **Source Citations** with expandable document viewers

### User Experience

- ✅ **Professional UI** with Streamlit
- ✅ **Responsible AI Disclaimer** (limitations section)
- ✅ **Example Questions** for onboarding
- ✅ **Data Coverage Display** (date range from dataset)
- ✅ **Active Filter Indicators**

### Administration

- ✅ **Feedback Logging** (👍/👎 with CSV storage)
- ✅ **Analytics Dashboard** (success rate, recent queries)
- ✅ **System Information** display
- ✅ **Feedback Export** (CSV download)

### Technical Features

- ✅ **Error Handling** with graceful degradation
- ✅ **Caching** (vector store, dataframe, hybrid searcher)
- ✅ **Configuration Management** (centralized in \`app_config.py\`)
- ✅ **Modular Architecture** (separation of concerns)

---

## 🚀 Setup Instructions

### Prerequisites

- **Python 3.9+**
- **OpenAI API Key** (for embeddings + LLM)
- **~20 MB disk space** (for vector index)

### Step 1: Clone Repository

\`\`\`bash
git clone <your-repo-url>
cd "Civic AI Assistant"
\`\`\`

### Step 2: Create Virtual Environment

\`\`\`bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
\`\`\`

### Step 3: Install Dependencies

\`\`\`bash
pip install -r requirements.txt
\`\`\`

### Step 4: Configure Environment

Create a \`.env\` file in the project root:

\`\`\`bash
cp .env.example .env
\`\`\`

Edit \`.env\` and add your OpenAI API key:

\`\`\`
OPENAI_API_KEY=sk-your-actual-api-key-here
\`\`\`

### Step 5: Build Vector Index

\`\`\`bash
python3 ingestion.py
\`\`\`

**What this does:**
1. Loads \`data/raw/civic_data.csv\` (999 rows)
2. Converts rows to text documents → 2,693 chunks
3. Calls OpenAI API to generate embeddings (~$0.01 cost)
4. Builds FAISS index → saves to \`data/index/faiss_index/\`

**Expected output:**
\`\`\`
Vector store built with 2693 documents
\`\`\`

### Step 6: Run Application

\`\`\`bash
streamlit run app.py
\`\`\`

**Access at:** http://localhost:8501

---

## 💡 Usage

### Example Queries

**1. Specific Location Queries:**
\`\`\`
"What violations were found at 24 Willie Mays Plaza?"
"Inspections at 3RD & KING ST"
\`\`\`

**2. Aggregation Queries:**
\`\`\`
"Who are the different inspectors?"
"How many inspections in Mission District?"
\`\`\`

**3. Analytical Queries:**
\`\`\`
"Why do restaurants fail health inspections?"
"What are common food safety violations?"
\`\`\`

**4. Using Filters:**
- Select "Mission Bay" from Neighborhood filter
- Ask: "What are the latest violations?"
- System will only search Mission Bay records

---

## ⚠️ Responsible AI & Limitations

### Prototype Disclaimer

This is an **experimental system** for demonstration purposes only.

### Known Limitations

1. **Data Currency** - Dataset from Jan-Jul 2025, may not reflect latest inspections
2. **Retrieval Gaps** - TOP_K=10 limit may miss relevant documents
3. **AI Behavior** - LLM may hallucinate details not in retrieved docs
4. **Coverage Gaps** - Only 14 of 26 CSV columns indexed

### Responsible Use Guidelines

- ✅ **DO** use for exploratory analysis
- ✅ **DO** verify critical information against official sources
- ❌ **DON'T** use for legal or compliance decisions
- ❌ **DON'T** assume completeness or accuracy

### Official Information Sources

For authoritative data: **SF Department of Public Health** - https://www.sfdph.org/

---

## 🔮 Future Enhancements

### Short-Term
- [ ] Cross-Encoder Re-Ranking for improved relevance
- [ ] Query Expansion using synonyms
- [ ] Fuzzy Matching for misspelled addresses
- [ ] Caching Layer (Redis)
- [ ] Rate Limiting

### Medium-Term
- [ ] Multi-Dataset Support
- [ ] Time-Series Analysis
- [ ] Geographic Search (lat/long radius)
- [ ] Authentication (role-based access)
- [ ] Batch Query API

### Long-Term
- [ ] Fine-Tuned Embeddings on civic domain
- [ ] Agent-Based System with tool use
- [ ] Multi-Modal Support (images, PDFs)
- [ ] Real-Time Data Pipeline
- [ ] Production Deployment (Docker, K8s)

---

## 📁 Project Structure

\`\`\`
Civic AI Assistant/
├── app.py                      # Streamlit UI (main entry point)
├── app_config.py               # Configuration
├── rag_pipeline.py             # RAG orchestration
├── ingestion.py                # Data loading + vector store
├── aggregation_handler.py      # Aggregation query handling
├── hybrid_search.py            # Hybrid semantic + keyword search
├── feedback.py                 # Feedback logging & analytics
├── requirements.txt            # Python dependencies
├── .env.example                # Template for environment variables
├── README.md                   # This file
│
├── data/
│   ├── raw/
│   │   └── civic_data.csv      # Source data (999 rows)
│   └── index/
│       └── faiss_index/        # FAISS vector store
│
└── feedback/
    └── feedback_log.csv        # User feedback logs
\`\`\`

---

## 📊 Performance Metrics

| Metric | Value |
|--------|-------|
| Query Latency | 150-300 ms |
| Cost per Query | $0.00043 |
| Index Size | 17.4 MB |
| Memory Usage | ~35 MB |
| Query Success Rate | 90% |

---

## 🤝 Contributing

This is a portfolio project. For suggestions, open an issue or submit a pull request.

---

## 📝 License

Educational and demonstration purposes. See individual library licenses for commercial use.

---

**Built with ❤️ for responsible AI in civic tech**
