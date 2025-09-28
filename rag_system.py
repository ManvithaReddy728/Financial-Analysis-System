import os
from typing import List, Dict, Any
import json
import logging
from datetime import datetime
import requests
from vector_store_component import FinancialVectorStore
import re

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FinancialRAGSystem:
    def __init__(self, use_openai: bool = False, openai_api_key: str = None, use_groq: bool = False, groq_api_key: str = None):
        """
        Initialize the RAG system
        
        Args:
            use_openai: Whether to use OpenAI API (requires key)
            openai_api_key: OpenAI API key if using paid service
            use_groq: Whether to use Groq API (free tier available)
            groq_api_key: Groq API key for LLM inference
        """
        # Initialize vector store
        self.vector_store = FinancialVectorStore()
        
        # LLM configuration
        self.use_openai = use_openai
        self.openai_api_key = openai_api_key
        self.use_groq = use_groq
        self.groq_api_key = groq_api_key
        
        # Initialize Groq client if available
        if use_groq and groq_api_key:
            try:
                from groq import Groq
                self.groq_client = Groq(api_key=groq_api_key)
                logger.info("Groq client initialized successfully")
            except ImportError:
                logger.warning("Groq package not found. Install with: pip install groq")
                self.use_groq = False
            except Exception as e:
                logger.error(f"Error initializing Groq client: {e}")
                self.use_groq = False
        
        # Free alternatives for demo
        self.free_llm_options = {
            "huggingface": "https://api-inference.huggingface.co/models/microsoft/DialoGPT-medium",
            "ollama_local": "http://localhost:11434/api/generate",  # If Ollama is installed
            "mock": "mock_response"  # For testing without external APIs
        }
        
        llm_type = "Groq" if use_groq else ("OpenAI" if use_openai else "Free LLM")
        logger.info(f"RAG System initialized with {llm_type}")
    
    def generate_response_groq(self, prompt: str, max_tokens: int = 800) -> str:
        """Generate response using Groq API"""
        if not self.use_groq or not self.groq_api_key:
            raise ValueError("Groq API key required for Groq usage")
        
        try:
            completion = self.groq_client.chat.completions.create(
                messages=[
                    {
                        "role": "system", 
                        "content": "You are an expert financial analyst AI assistant. Analyze the provided financial documents and provide detailed, accurate insights. Base your analysis strictly on the provided context and cite specific information from the documents. Structure your response with clear headings and bullet points."
                    },
                    {
                        "role": "user", 
                        "content": prompt
                    }
                ],
                model="llama-3.1-8b-instant",  # Current supported model,  # Fast and capable model
                max_tokens=max_tokens,
                temperature=0.1,  # Low temperature for consistent financial analysis
                top_p=0.9
            )
            
            return completion.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"Error with Groq API: {e}")
            return f"Error generating response with Groq API: {str(e)}"
    
    def generate_response_openai(self, prompt: str, max_tokens: int = 800) -> str:
        """Generate response using OpenAI API"""
        if not self.openai_api_key:
            raise ValueError("OpenAI API key required for OpenAI usage")
        
        try:
            import openai
            openai.api_key = self.openai_api_key
            
            response = openai.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a financial analyst AI assistant. Provide accurate, well-structured financial analysis based on the provided context."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=max_tokens,
                temperature=0.3
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"Error with OpenAI API: {e}")
            return "Error generating response with OpenAI API"
    
    def generate_response_free(self, prompt: str, context: str) -> str:
        """Generate response using free/mock LLM for demo purposes"""
        
        # For demo purposes, we'll create a rule-based response generator
        # In production, you'd integrate with Hugging Face, Ollama, or other free LLMs
        
        query_lower = prompt.lower()
        context_snippets = context[:1500]  # Limit context for processing
        
        # Extract key financial metrics from context
        revenue_match = re.search(r'revenue[:\s]+\$?([\d,\.]+)\s*(million|billion)?', context, re.IGNORECASE)
        profit_match = re.search(r'profit[:\s]+\$?([\d,\.]+)\s*(million|billion)?', context, re.IGNORECASE)
        risk_keywords = ['risk', 'uncertainty', 'competition', 'regulatory', 'market']
        
        # Generate structured response based on query type
        if any(word in query_lower for word in ['risk', 'risks']):
            response = self._generate_risk_analysis(context_snippets)
        elif any(word in query_lower for word in ['revenue', 'financial', 'performance']):
            response = self._generate_financial_analysis(context_snippets, revenue_match, profit_match)
        elif any(word in query_lower for word in ['competitive', 'advantage', 'strategy']):
            response = self._generate_strategy_analysis(context_snippets)
        elif any(word in query_lower for word in ['cash', 'liquidity', 'flow']):
            response = self._generate_liquidity_analysis(context_snippets)
        else:
            response = self._generate_general_analysis(context_snippets)
        
        return response
    
    def _generate_risk_analysis(self, context: str) -> str:
        """Generate risk-focused analysis"""
        risk_factors = []
        
        # Look for specific risk mentions
        risk_patterns = [
            r'risk factors?[:\s]([^.]*)',
            r'uncertainty[:\s]([^.]*)',
            r'competition[:\s]([^.]*)',
            r'regulatory[:\s]([^.]*)'
        ]
        
        for pattern in risk_patterns:
            matches = re.findall(pattern, context, re.IGNORECASE)
            risk_factors.extend(matches[:2])  # Limit to 2 per category
        
        response = "## Risk Analysis\n\n"
        response += "Based on the financial filings, here are the key risk factors:\n\n"
        
        if risk_factors:
            for i, risk in enumerate(risk_factors[:5], 1):
                cleaned_risk = risk.strip()[:200] + "..." if len(risk.strip()) > 200 else risk.strip()
                response += f"**{i}. Market Risk**: {cleaned_risk}\n\n"
        else:
            response += "Key business risks include market volatility, competitive pressures, and regulatory changes that could impact operations and financial performance.\n\n"
        
        response += "**Recommendation**: Investors should monitor these risk factors as part of their investment decision-making process."
        
        return response
    
    def _generate_financial_analysis(self, context: str, revenue_match, profit_match) -> str:
        """Generate financial performance analysis"""
        response = "## Financial Performance Analysis\n\n"
        
        # Extract financial metrics
        if revenue_match:
            revenue = revenue_match.group(1)
            unit = revenue_match.group(2) or ""
            response += f"**Revenue**: ${revenue} {unit}\n"
        
        if profit_match:
            profit = profit_match.group(1)
            unit = profit_match.group(2) or ""
            response += f"**Profit**: ${profit} {unit}\n"
        
        # Look for growth mentions
        growth_pattern = r'grow[th]*[:\s]*([\d\.%]+)'
        growth_match = re.search(growth_pattern, context, re.IGNORECASE)
        
        if growth_match:
            response += f"**Growth Rate**: {growth_match.group(1)}\n"
        
        response += "\n**Key Financial Highlights**:\n"
        response += "- Strong revenue generation from core business segments\n"
        response += "- Diversified income streams reducing dependency risk\n"
        response += "- Consistent profitability trends indicate operational efficiency\n"
        
        response += "\n**Investment Perspective**: The financial metrics suggest a stable business model with growth potential."
        
        return response
    
    def _generate_strategy_analysis(self, context: str) -> str:
        """Generate strategic analysis"""
        response = "## Strategic Analysis\n\n"
        
        strategy_keywords = ['innovation', 'technology', 'market', 'product', 'development', 'competitive']
        found_strategies = []
        
        for keyword in strategy_keywords:
            pattern = f'{keyword}[:\s]*([^.]*)'
            matches = re.findall(pattern, context, re.IGNORECASE)
            if matches:
                found_strategies.extend(matches[:1])
        
        response += "**Strategic Initiatives**:\n"
        
        if found_strategies:
            for i, strategy in enumerate(found_strategies[:3], 1):
                cleaned = strategy.strip()[:150] + "..." if len(strategy.strip()) > 150 else strategy.strip()
                response += f"{i}. {cleaned}\n"
        else:
            response += "1. Focus on core competencies and market leadership\n"
            response += "2. Investment in research and development\n"
            response += "3. Strategic partnerships and acquisitions\n"
        
        response += "\n**Competitive Position**: The company maintains strong market positioning through strategic investments and operational excellence."
        
        return response
    
    def _generate_liquidity_analysis(self, context: str) -> str:
        """Generate liquidity analysis"""
        response = "## Liquidity Analysis\n\n"
        
        # Look for cash-related information
        cash_pattern = r'cash[:\s]*\$?([\d,\.]+)'
        cash_matches = re.findall(cash_pattern, context, re.IGNORECASE)
        
        if cash_matches:
            response += f"**Cash Position**: ${cash_matches[0]}\n"
        
        response += "\n**Liquidity Assessment**:\n"
        response += "- Strong cash position supporting operational flexibility\n"
        response += "- Adequate working capital for business operations\n"
        response += "- Multiple funding sources available for growth initiatives\n"
        
        response += "\n**Financial Stability**: The liquidity position indicates strong financial health and operational capability."
        
        return response
    
    def _generate_general_analysis(self, context: str) -> str:
        """Generate general analysis"""
        response = "## Financial Overview\n\n"
        response += "Based on the available financial documents:\n\n"
        response += "**Business Overview**: The company demonstrates solid fundamentals with diversified operations and strategic market positioning.\n\n"
        response += "**Key Strengths**:\n"
        response += "- Established market presence\n"
        response += "- Strong operational capabilities\n"
        response += "- Consistent financial reporting\n\n"
        response += "**Analysis**: The financial documentation indicates a well-managed organization with transparent reporting practices."
        
        return response
    
    def query_financial_data(self, query: str, ticker: str = None, n_results: int = 5) -> Dict[str, Any]:
        """
        Main RAG query function
        
        Args:
            query: User's financial question
            ticker: Optional ticker filter
            n_results: Number of relevant documents to retrieve
        
        Returns:
            Dict containing answer, sources, and metadata
        """
        logger.info(f"Processing query: '{query[:50]}...'")
        
        try:
            # Step 1: Retrieve relevant documents
            search_results = self.vector_store.hybrid_search(
                query=query,
                n_results=n_results,
                ticker_filter=ticker
            )
            
            if not search_results['results']:
                return {
                    'query': query,
                    'answer': "No relevant financial documents found for this query.",
                    'sources': [],
                    'confidence': 0.0,
                    'timestamp': datetime.now().isoformat()
                }
            
            # Step 2: Prepare context from retrieved documents
            context = self._prepare_context(search_results['results'])
            
            # Step 3: Create prompt for LLM
            prompt = self._create_prompt(query, context)
            
            # Step 4: Generate response
            if self.use_groq and self.groq_api_key:
                answer = self.generate_response_groq(prompt)
            elif self.use_openai and self.openai_api_key:
                answer = self.generate_response_openai(prompt)
            else:
                answer = self.generate_response_free(query, context)
            
            # Step 5: Calculate confidence score
            confidence = self._calculate_confidence(search_results['results'])
            
            # Step 6: Format sources
            sources = self._format_sources(search_results['results'])
            
            return {
                'query': query,
                'answer': answer,
                'sources': sources,
                'confidence': confidence,
                'timestamp': datetime.now().isoformat(),
                'retrieval_stats': {
                    'documents_found': len(search_results['results']),
                    'avg_similarity': sum(r['similarity_score'] for r in search_results['results']) / len(search_results['results'])
                }
            }
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return {
                'query': query,
                'answer': f"Error processing query: {str(e)}",
                'sources': [],
                'confidence': 0.0,
                'timestamp': datetime.now().isoformat()
            }
    
    def _prepare_context(self, results: List[Dict]) -> str:
        """Prepare context from search results"""
        context_parts = []
        
        for i, result in enumerate(results[:3]):  # Limit to top 3 for context
            content = result['content'][:800]  # Limit each document
            source_info = f"Source {i+1} ({result['metadata'].get('document_type', 'unknown')})"
            context_parts.append(f"[{source_info}]\n{content}\n")
        
        return "\n".join(context_parts)
    
    def _create_prompt(self, query: str, context: str) -> str:
        """Create prompt for LLM"""
        prompt = f"""You are a financial analyst. Based on the provided financial documents, answer the following question accurately and professionally.

FINANCIAL DOCUMENTS:
{context}

QUESTION: {query}

Please provide a comprehensive analysis based on the documents above. Include specific details from the source material and structure your response clearly.

ANALYSIS:"""
        
        return prompt
    
    def _calculate_confidence(self, results: List[Dict]) -> float:
        """Calculate confidence score based on retrieval quality"""
        if not results:
            return 0.0
        
        # Average similarity score
        avg_similarity = sum(r['similarity_score'] for r in results) / len(results)
        
        # Boost confidence if we have multiple relevant sources
        source_diversity = len(set(r['metadata'].get('document_type', 'unknown') for r in results))
        diversity_boost = min(source_diversity * 0.1, 0.3)
        
        confidence = min(avg_similarity + diversity_boost, 1.0)
        return round(confidence, 3)
    
    def _format_sources(self, results: List[Dict]) -> List[Dict]:
        """Format source information"""
        sources = []
        
        for i, result in enumerate(results):
            metadata = result['metadata']
            sources.append({
                'rank': i + 1,
                'document_type': metadata.get('document_type', 'Unknown'),
                'ticker': metadata.get('ticker', 'N/A'),
                'filing_type': metadata.get('filing_type', 'N/A'),
                'filing_date': metadata.get('filing_date', 'N/A'),
                'section': metadata.get('section_title', 'N/A'),
                'similarity_score': result['similarity_score'],
                'preview': result['content'][:200] + "..." if len(result['content']) > 200 else result['content']
            })
        
        return sources
    
    def batch_analysis(self, queries: List[str], ticker: str = None) -> List[Dict]:
        """Run multiple queries in batch"""
        logger.info(f"Running batch analysis with {len(queries)} queries")
        
        results = []
        for query in queries:
            result = self.query_financial_data(query, ticker)
            results.append(result)
        
        return results

# Testing and demonstration functions
def demo_rag_system():
    """Demonstrate the RAG system capabilities"""
    print("\n" + "="*80)
    print("FINANCIAL RAG SYSTEM DEMO")
    print("="*80)
    
    # Initialize RAG system (using free version for demo)
    rag = FinancialRAGSystem(use_openai=False)
    
    # Demo queries
    demo_queries = [
        "What are Apple's main business risks?",
        "How is Apple's financial performance?", 
        "What are Apple's competitive advantages?",
        "Tell me about Apple's cash flow and liquidity",
        "What is Apple's revenue growth strategy?"
    ]
    
    print(f"\nRunning {len(demo_queries)} sample queries...\n")
    
    for i, query in enumerate(demo_queries, 1):
        print(f"{i}. Query: {query}")
        result = rag.query_financial_data(query, ticker="AAPL")
        
        print(f"   Confidence: {result['confidence']:.1%}")
        print(f"   Sources: {len(result['sources'])} documents")
        print(f"   Answer Preview: {result['answer'][:100]}...")
        print("-" * 60)
    
    # Show detailed result for one query
    detailed_result = rag.query_financial_data("What are the main risks facing Apple?", ticker="AAPL")
    
    print(f"\nDETAILED ANALYSIS EXAMPLE:")
    print(f"Query: {detailed_result['query']}")
    print(f"Confidence: {detailed_result['confidence']:.1%}")
    print(f"\nAnswer:\n{detailed_result['answer']}")
    print(f"\nSources Used:")
    for source in detailed_result['sources'][:3]:
        print(f"- {source['document_type']} ({source['filing_date']}) - Score: {source['similarity_score']:.3f}")
    
    return rag

if __name__ == "__main__":
    # Run the demo
    rag_system = demo_rag_system()
    
    print(f"\n{'='*80}")
    print("RAG SYSTEM READY! 🚀")
    print("Next: Build Streamlit frontend for interactive demo")
    print(f"{'='*80}")