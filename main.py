#!/usr/bin/env python3
"""
AI Crypto Sentiment Agent: RAG-based cryptocurrency news analysis system.

This agent fetches cryptocurrency news, embeds it using OpenAI embeddings,
stores documents in FAISS vector store, and analyzes sentiment using LLM chains.
"""

import os
from typing import List, Dict, Any
from dotenv import load_dotenv
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.schema import Document
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate

load_dotenv()

# Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY environment variable is not set. Please configure .env file.")

CRYPTO_NEWS_SOURCES = {
    "Bitcoin": [
        "Bitcoin reaches all-time high as institutional adoption accelerates. Major corporations announce crypto treasury allocations.",
        "Bitcoin network experiences record transaction volume. Mining difficulty increases 15% amid market optimism.",
        "Regulatory clarity boosts Bitcoin sentiment. Federal officials discuss blockchain technology framework."
    ],
    "Ethereum": [
        "Ethereum layer 2 solutions gain traction. Arbitrum and Optimism report 3x increase in active addresses.",
        "Ethereum staking rewards reach 4% APY. Network security enhanced with latest protocol upgrade.",
        "DeFi protocols on Ethereum locked value exceeds $100B. Smart contract innovation accelerates development."
    ],
    "Crypto Market": [
        "Altcoins show strong performance following Bitcoin surge. Market cap reaches $2.5 trillion milestone.",
        "Crypto derivatives market grows 40% YoY. Options trading volume hits record highs on major exchanges.",
        "NFT market sentiment improves with utility-focused projects. Gaming and metaverse tokens gain momentum."
    ]
}


class CryptoSentimentAgent:
    """RAG-based agent for cryptocurrency news sentiment analysis."""

    def __init__(self):
        """Initialize embeddings model and LLM."""
        self.embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
        self.llm = ChatOpenAI(
            model_name="gpt-3.5-turbo",
            temperature=0.7,
            openai_api_key=OPENAI_API_KEY
        )
        self.vector_store = None
        self.chain = None

    def build_document_store(self) -> None:
        """Create FAISS vector store from simulated crypto news."""
        documents = self._create_news_documents()
        
        print(f"[INFO] Creating FAISS vector store with {len(documents)} documents...")
        self.vector_store = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings
        )
        print("[SUCCESS] Vector store initialized with crypto news data.")

    def _create_news_documents(self) -> List[Document]:
        """Convert simulated crypto news into LangChain Document objects."""
        documents = []
        for topic, news_items in CRYPTO_NEWS_SOURCES.items():
            for idx, content in enumerate(news_items):
                doc = Document(
                    page_content=content,
                    metadata={
                        "topic": topic,
                        "source_id": f"{topic.lower().replace(' ', '_')}_{idx}",
                        "category": "cryptocurrency_news"
                    }
                )
                documents.append(doc)
        return documents

    def setup_qa_chain(self) -> None:
        """Initialize the QA chain for sentiment analysis."""
        if self.vector_store is None:
            raise RuntimeError("Vector store not initialized. Call build_document_store first.")

        prompt_template = """You are a cryptocurrency sentiment analysis expert. 
Based on the following news and market data, provide a comprehensive sentiment analysis.
Include: overall sentiment (positive/negative/neutral), key drivers, and investment implications.

News context:
{context}

Question: {question}

Detailed analysis:"""

        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )

        self.chain = load_qa_chain(
            llm=self.llm,
            chain_type="stuff",
            prompt=prompt
        )
        print("[SUCCESS] QA chain initialized.")

    def analyze_sentiment(self, query: str) -> Dict[str, Any]:
        """Retrieve relevant documents and analyze sentiment."""
        if self.chain is None:
            raise RuntimeError("QA chain not initialized. Call setup_qa_chain first.")

        print(f"\n[QUERY] {query}")
        print("-" * 80)

        # Retrieve relevant documents from vector store
        relevant_docs = self.vector_store.similarity_search(query, k=3)
        print(f"[RETRIEVAL] Found {len(relevant_docs)} relevant documents.")
        
        for idx, doc in enumerate(relevant_docs, 1):
            print(f"  [{idx}] {doc.metadata['topic']} | Source: {doc.metadata['source_id']}")

        # Run QA chain
        result = self.chain.run(
            input_documents=relevant_docs,
            question=query
        )

        return {
            "query": query,
            "retrieved_docs_count": len(relevant_docs),
            "analysis": result,
            "sources": [doc.metadata["source_id"] for doc in relevant_docs]
        }

    def run_analysis_pipeline(self) -> None:
        """Execute complete sentiment analysis pipeline."""
        print("\n" + "=" * 80)
        print("CRYPTO SENTIMENT ANALYSIS AGENT")
        print("=" * 80)

        # Initialize RAG system
        self.build_document_store()
        self.setup_qa_chain()

        # Example queries
        queries = [
            "What is the current sentiment around Bitcoin and institutional adoption?",
            "How are Layer 2 solutions performing on Ethereum?",
            "What is the overall crypto market sentiment?",
        ]

        results = []
        for query in queries:
            result = self.analyze_sentiment(query)
            results.append(result)
            print(f"\n[ANALYSIS]:\n{result['analysis']}\n")
            print("-" * 80)

        # Summary report
        self._print_summary_report(results)

    def _print_summary_report(self, results: List[Dict[str, Any]]) -> None:
        """Generate and print analysis summary."""
        print("\n" + "=" * 80)
        print("ANALYSIS SUMMARY REPORT")
        print("=" * 80)
        print(f"Total queries processed: {len(results)}")
        print(f"Total documents retrieved: {sum(r['retrieved_docs_count'] for r in results)}")
        print("\nQueries analyzed:")
        for idx, result in enumerate(results, 1):
            print(f"  [{idx}] {result['query']}")
            print(f"       Sources: {', '.join(result['sources'])}\n")


def main():
    """Entry point for the crypto sentiment analysis agent."""
    try:
        agent = CryptoSentimentAgent()
        agent.run_analysis_pipeline()
        print("[SUCCESS] Analysis pipeline completed successfully.\n")
    except Exception as e:
        print(f"[ERROR] {str(e)}")
        raise


if __name__ == "__main__":
    main()
