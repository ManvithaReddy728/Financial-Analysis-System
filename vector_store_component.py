import json
import os
import chromadb
from sentence_transformers import SentenceTransformer
import pandas as pd
from typing import List, Dict, Any, Tuple
import logging
import uuid
from datetime import datetime
import numpy as np

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FinancialVectorStore:
    def __init__(self, data_dir: str = "financial_data", vector_db_path: str = "chroma_db"):
        self.data_dir = data_dir
        self.vector_db_path = vector_db_path
        
        # Initialize embedding model (free, no API key needed)
        logger.info("Loading embedding model...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Initialize ChromaDB
        self.chroma_client = chromadb.PersistentClient(path=vector_db_path)
        
        # Create or get collection
        self.collection = self.chroma_client.get_or_create_collection(
            name="financial_documents",
            metadata={"description": "Financial documents and data"}
        )
        
        logger.info("Vector store initialized")
    
    def load_company_data(self, ticker: str) -> Dict:
        """Load processed company data"""
        data_path = os.path.join(self.data_dir, ticker, 'processed_data.json')
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"No data found for {ticker}. Run ingestion first.")
        
        with open(data_path, 'r') as f:
            return json.load(f)
    
    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Create embeddings for text chunks"""
        logger.info(f"Creating embeddings for {len(texts)} text chunks...")
        
        # Process in batches to handle memory efficiently
        batch_size = 32
        embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.embedding_model.encode(
                batch,
                convert_to_tensor=False,
                show_progress_bar=True
            ).tolist()
            embeddings.extend(batch_embeddings)
        
        logger.info(f"Created {len(embeddings)} embeddings")
        return embeddings
    
    def prepare_documents_for_vectorstore(self, company_data: Dict) -> Tuple[List[str], List[Dict], List[str]]:
        """Prepare documents, metadata, and IDs for vector store"""
        documents = []
        metadatas = []
        ids = []
        
        ticker = company_data['ticker']
        company_info = company_data.get('company_info', {})
        stock_data = company_data.get('stock_data', {})
        
        # Add company overview document
        overview_text = f"""
        Company: {company_info.get('company_name', ticker)}
        Ticker: {ticker}
        Sector: {company_info.get('sector', 'N/A')}
        Industry: {company_info.get('industry', 'N/A')}
        Market Cap: ${company_info.get('market_cap', 0):,.0f}
        Revenue: ${company_info.get('revenue', 0):,.0f}
        PE Ratio: {company_info.get('pe_ratio', 0):.2f}
        Profit Margin: {company_info.get('profit_margin', 0):.2%}
        Current Stock Price: ${stock_data.get('latest_price', 0):.2f}
        30-Day Price Change: {stock_data.get('price_change_1m', 0):.2%}
        Description: {company_info.get('description', '')[:500]}...
        """
        
        documents.append(overview_text)
        metadatas.append({
            'ticker': ticker,
            'document_type': 'company_overview',
            'source': 'yahoo_finance',
            'date': datetime.now().isoformat()
        })
        ids.append(f"{ticker}_overview_{uuid.uuid4().hex[:8]}")
        
        # Add filing chunks
        for filing in company_data.get('filings', []):
            filing_metadata = filing.get('metadata', {})
            
            for i, chunk in enumerate(filing.get('chunks', [])):
                chunk_text = chunk.get('text', '')
                section_title = chunk.get('section_title', f'Section {i+1}')
                
                if len(chunk_text.strip()) < 50:  # Skip very short chunks
                    continue
                
                documents.append(chunk_text)
                metadatas.append({
                    'ticker': ticker,
                    'document_type': 'sec_filing',
                    'filing_type': filing_metadata.get('form', ''),
                    'filing_date': filing_metadata.get('filing_date', ''),
                    'section_title': section_title,
                    'chunk_index': i,
                    'source': 'sec_edgar'
                })
                ids.append(f"{ticker}_{filing_metadata.get('form', 'filing')}_{filing_metadata.get('filing_date', 'unknown')}_{i}_{uuid.uuid4().hex[:8]}")
        
        logger.info(f"Prepared {len(documents)} documents for {ticker}")
        return documents, metadatas, ids
    
    def add_company_to_vectorstore(self, ticker: str):
        """Add a company's data to the vector store"""
        logger.info(f"Adding {ticker} to vector store...")
        
        # Load company data
        company_data = self.load_company_data(ticker)
        
        # Prepare documents
        documents, metadatas, ids = self.prepare_documents_for_vectorstore(company_data)
        
        if not documents:
            logger.warning(f"No documents found for {ticker}")
            return
        
        # Create embeddings
        embeddings = self.create_embeddings(documents)
        
        # Add to ChromaDB
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
            ids=ids
        )
        
        logger.info(f"Successfully added {len(documents)} documents for {ticker} to vector store")
    
    def search_similar_documents(self, query: str, n_results: int = 5, ticker_filter: str = None) -> Dict:
        """Search for similar documents"""
        logger.info(f"Searching for: '{query[:50]}...'")
        
        # Create query embedding
        query_embedding = self.embedding_model.encode([query]).tolist()[0]
        
        # Prepare filter
        where_filter = {}
        if ticker_filter:
            where_filter['ticker'] = ticker_filter
        
        # Search in ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter if where_filter else None,
            include=['documents', 'metadatas', 'distances']
        )
        
        # Format results
        formatted_results = []
        for i, (doc, metadata, distance) in enumerate(zip(
            results['documents'][0],
            results['metadatas'][0], 
            results['distances'][0]
        )):
            # Ensure distance is positive and convert to similarity properly
            distance = max(0, float(distance))  # Ensure non-negative
            similarity = max(0, min(1, 1 - distance))  # Clamp between 0 and 1
            
            formatted_results.append({
                'rank': i + 1,
                'content': doc,
                'metadata': metadata,
                'similarity_score': similarity,
                'source': f"{metadata.get('ticker', '')} - {metadata.get('document_type', '')}"
            })
        
        logger.info(f"Found {len(formatted_results)} relevant documents")
        return {
            'query': query,
            'results': formatted_results,
            'total_results': len(formatted_results)
        }
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about the vector store"""
        try:
            count = self.collection.count()
            
            # Get some sample metadata to understand data distribution
            sample_results = self.collection.get(limit=100, include=['metadatas'])
            
            # Analyze by ticker and document type
            tickers = {}
            doc_types = {}
            
            for metadata in sample_results['metadatas']:
                ticker = metadata.get('ticker', 'unknown')
                doc_type = metadata.get('document_type', 'unknown')
                
                tickers[ticker] = tickers.get(ticker, 0) + 1
                doc_types[doc_type] = doc_types.get(doc_type, 0) + 1
            
            return {
                'total_documents': count,
                'companies': list(tickers.keys()),
                'documents_by_ticker': tickers,
                'documents_by_type': doc_types,
                'embedding_model': self.embedding_model.get_sentence_embedding_dimension()
            }
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {'error': str(e)}
    
    def hybrid_search(self, query: str, n_results: int = 10, ticker_filter: str = None) -> Dict:
        """Enhanced search with re-ranking and filtering"""
        
        # Get initial results
        results = self.search_similar_documents(query, n_results * 2, ticker_filter)
        
        # Simple re-ranking based on document type priority
        type_priority = {
            'company_overview': 1.1,  # Boost overview docs
            'sec_filing': 1.0,
            'news': 0.9
        }
        
        # Re-rank results - but ensure we don't create negative values
        for result in results['results']:
            doc_type = result['metadata'].get('document_type', 'unknown')
            priority_boost = type_priority.get(doc_type, 1.0)
            
            # Apply boost but keep similarity score valid (0-1)
            original_score = result['similarity_score']
            boosted_score = original_score * priority_boost
            
            # Don't let boosting create values > 1.0
            result['similarity_score'] = min(1.0, max(0.0, boosted_score))
        
        # Sort by adjusted similarity score
        results['results'].sort(key=lambda x: x['similarity_score'], reverse=True)
        
        # Return top n_results
        results['results'] = results['results'][:n_results]
        results['total_results'] = len(results['results'])
        
        return results
    
    def delete_company_data(self, ticker: str):
        """Delete all data for a specific company"""
        try:
            # Get all documents for the ticker
            results = self.collection.get(
                where={'ticker': ticker},
                include=['metadatas']
            )
            
            if results['ids']:
                self.collection.delete(ids=results['ids'])
                logger.info(f"Deleted {len(results['ids'])} documents for {ticker}")
            else:
                logger.info(f"No documents found for {ticker}")
                
        except Exception as e:
            logger.error(f"Error deleting data for {ticker}: {e}")

# Usage and testing functions
def test_vector_store():
    """Test the vector store functionality"""
    vs = FinancialVectorStore()
    
    # Add Apple data (assuming it exists)
    try:
        vs.add_company_to_vectorstore("AAPL")
        
        # Test searches
        test_queries = [
            "What are the main business risks?",
            "Revenue and financial performance",
            "Apple's competitive advantages",
            "Cash flow and liquidity",
            "Research and development spending"
        ]
        
        print("\n" + "="*60)
        print("TESTING FINANCIAL VECTOR STORE")
        print("="*60)
        
        # Show collection stats
        stats = vs.get_collection_stats()
        print(f"\nCollection Statistics:")
        print(f"Total documents: {stats.get('total_documents', 0)}")
        print(f"Companies: {', '.join(stats.get('companies', []))}")
        print(f"Document types: {list(stats.get('documents_by_type', {}).keys())}")
        
        print(f"\n{'Query':<40} {'Top Result':<30} {'Score':<10}")
        print("-" * 80)
        
        for query in test_queries:
            results = vs.search_similar_documents(query, n_results=1)
            if results['results']:
                top_result = results['results'][0]
                source = top_result['source'][:28] + "..." if len(top_result['source']) > 28 else top_result['source']
                score = f"{top_result['similarity_score']:.3f}"
                print(f"{query[:38]:<40} {source:<30} {score:<10}")
            
        return vs
        
    except Exception as e:
        print(f"Error testing vector store: {e}")
        return None

if __name__ == "__main__":
    # Test the vector store
    vector_store = test_vector_store()
    
    if vector_store:
        print(f"\n{'='*60}")
        print("Vector store setup complete!")
        print("Ready for RAG implementation...")
        print(f"{'='*60}")