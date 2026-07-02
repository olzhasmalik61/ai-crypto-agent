# AI Crypto Sentiment Agent

A professional-grade RAG (Retrieval-Augmented Generation) agent for cryptocurrency news sentiment analysis. This project demonstrates advanced AI engineering practices using LangChain, OpenAI embeddings, and FAISS vector search.

## Overview

The AI Crypto Sentiment Agent simulates fetching cryptocurrency news from multiple sources, embeds documents using OpenAI's embedding models, and leverages a FAISS vector store to retrieve contextually relevant information. A large language model then analyzes sentiment and provides investment implications based on retrieved data.

This is a production-ready CV project showcasing:
- Advanced RAG pipeline architecture
- Vector database integration
- LLM chain orchestration
- Structured information retrieval
- Professional code organization

## System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Input Layer                            │
│         (Crypto News + Market Data Sources)              │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│            Document Processing                           │
│   (Convert raw text to LangChain Document objects)       │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│           Embedding Layer                                │
│    (OpenAI text-embedding-3-small model)                 │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│          Vector Database (FAISS)                         │
│       (Semantic similarity indexing & retrieval)         │
└────────────────────┬────────────────────────────────────┘
                     │
         ┌───────────┴────────────┐
         │                        │
┌────────▼──────┐      ┌──────────▼──────┐
│   User Query  │      │ Retrieval (k=3) │
│  Embedding    │      │  Most similar   │
└────────┬──────┘      │  documents      │
         │             └──────────┬──────┘
         └────────────┬───────────┘
                      │
        ┌─────────────▼──────────────┐
        │   LLM Chain (GPT-3.5)      │
        │  - Context from documents  │
        │  - Task: sentiment analysis│
        │  - Output: structured text │
        └─────────────┬──────────────┘
                      │
        ┌─────────────▼──────────────┐
        │  Output Layer              │
        │  - Sentiment score         │
        │  - Key drivers             │
        │  - Investment implications │
        └────────────────────────────┘
```

## Key Components

### 1. `CryptoSentimentAgent`
The main agent class orchestrating the RAG pipeline:
- **Document Store**: FAISS vector store initialized with crypto news
- **Embeddings**: OpenAI text embeddings for semantic representation
- **LLM**: GPT-3.5-turbo for multi-turn reasoning
- **QA Chain**: Combines retrieval and generation for sentiment analysis

### 2. Data Flow
1. Load simulated crypto news from multiple sources (Bitcoin, Ethereum, general market)
2. Convert text to LangChain Document objects with metadata
3. Generate embeddings and store in FAISS index
4. Accept user queries and embed them using the same model
5. Retrieve top-k most similar documents from the vector store
6. Feed retrieved documents + query to LLM for analysis
7. Return structured sentiment analysis with sources

### 3. Sentiment Analysis Features
- **Overall Sentiment**: Positive, negative, or neutral classification
- **Key Drivers**: Identification of major factors influencing market sentiment
- **Investment Implications**: Risk-reward analysis and recommendations

## Use Cases

- **Market Research**: Analyze crypto market sentiment in real-time
- **Risk Assessment**: Identify emerging risks from news patterns
- **Portfolio Decisions**: Inform investment decisions with sentiment data
- **News Aggregation**: Automatically categorize and analyze crypto news
- **Competitive Analysis**: Track sentiment across different crypto assets

## Installation

### Prerequisites
- Python 3.8+
- OpenAI API key (https://platform.openai.com/api-keys)

### Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/olzhasmalik61/ai-crypto-agent.git
   cd ai-crypto-agent
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Configure environment variables:
   ```bash
   cp .env.example .env
   # Edit .env and add your OpenAI API key
   ```

## Usage

Run the sentiment analysis pipeline:

```bash
python main.py
```

### Expected Output

The agent will:
1. Load simulated crypto news (9 documents across 3 topics)
2. Create FAISS vector store with embeddings
3. Process 3 example queries about Bitcoin, Ethereum, and general market sentiment
4. Return detailed sentiment analysis for each query
5. Generate a summary report with retrieved sources

Example output structure:
```
[QUERY] What is the current sentiment around Bitcoin and institutional adoption?
[RETRIEVAL] Found 3 relevant documents.
  [1] Bitcoin | Source: bitcoin_0
  [2] Bitcoin | Source: bitcoin_2
  [3] Crypto Market | Source: crypto_market_0

[ANALYSIS]:
[Detailed sentiment analysis with key drivers and implications]
```

## Project Structure

```
ai-crypto-agent/
├── main.py                 # Main agent implementation with RAG pipeline
├── requirements.txt        # Python package dependencies
├── .env.example           # Environment variable template
├── README.md              # This file
└── .gitignore            # Git ignore patterns
```

## Technical Highlights

### RAG Architecture
- **Retrieval**: Semantic similarity search using FAISS vector index
- **Augmentation**: Context-aware document embedding and retrieval
- **Generation**: Multi-turn LLM reasoning with retrieved context

### Production Considerations
- Proper error handling and validation
- Comprehensive logging and debug output
- Structured metadata for document tracking
- Modular class design for extensibility
- Type hints for code clarity

### Extensibility
Easily extend the agent to:
- Connect to real crypto news APIs (CoinGecko, NewsAPI)
- Add sentiment scoring metrics (compound scores, confidence intervals)
- Implement document caching for improved performance
- Support multiple embedding models
- Add support for multiple languages

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| langchain | 0.1.11 | LLM framework and RAG components |
| langchain-openai | 0.0.7 | OpenAI integration for LangChain |
| faiss-cpu | 1.7.4 | Vector database for semantic search |
| python-dotenv | 1.0.0 | Environment variable management |
| openai | 1.3.0 | OpenAI API client |
| requests | 2.31.0 | HTTP client for API calls |
| pandas | 2.1.0 | Data manipulation and analysis |
| numpy | 1.24.3 | Numerical computing |

## Performance Metrics

- **Embedding Generation**: ~1-2 seconds for 9 documents
- **Vector Search**: <100ms for similarity queries
- **LLM Inference**: ~3-5 seconds per analysis
- **Total Pipeline**: ~5-8 seconds for complete analysis cycle

## Future Enhancements

1. **Real-time Data Integration**: Connect to live crypto news APIs
2. **Advanced Sentiment Metrics**: Multi-class sentiment (bullish/bearish/neutral) with confidence scores
3. **Document Summarization**: Extractive and abstractive summarization of retrieved news
4. **Multi-modal Embeddings**: Support for text and image analysis
5. **Caching Layer**: Redis-backed caching for frequently accessed queries
6. **API Endpoint**: FastAPI wrapper for production deployment
7. **Monitoring**: Prometheus metrics and detailed logging

## Security Considerations

- Never commit `.env` file with real API keys
- Use `.env.example` as a template for configuration
- Rotate OpenAI API keys regularly
- Validate and sanitize user inputs before processing
- Monitor API usage and implement rate limiting

## License

MIT

## Author

Created as a professional AI engineering portfolio project demonstrating advanced RAG techniques and production-ready code practices.

## References

- [LangChain Documentation](https://docs.langchain.com/)
- [OpenAI Embeddings API](https://platform.openai.com/docs/guides/embeddings)
- [FAISS](https://github.com/facebookresearch/faiss)
- [RAG Pattern](https://arxiv.org/abs/2005.11401)
