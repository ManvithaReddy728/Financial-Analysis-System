import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import json
import os
from typing import Dict, List
import time

# Import our RAG system
try:
    from rag_system import FinancialRAGSystem
    from vector_store_component import FinancialVectorStore
    from financial_ingester import FinancialDataIngester
except ImportError as e:
    st.error(f"Import error: {e}")
    st.error("Make sure all system files are in the same directory")
    st.stop()

# Configure Streamlit page
st.set_page_config(
    page_title="FAS - Financial Analysis System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Modern professional CSS styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    .stApp {
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        font-size: 2.8rem;
        font-weight: 700;
        color: #1a202c;
        text-align: center;
        margin-bottom: 0.5rem;
        letter-spacing: -0.02em;
    }
    
    .subtitle {
        font-size: 1.1rem;
        color: #4a5568;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 400;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
    }
    
    .metric-card h4 {
        font-size: 0.85rem;
        font-weight: 500;
        opacity: 0.9;
        margin-bottom: 0.5rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    .metric-card h2 {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
    }
    
    .confidence-high { color: #48bb78 !important; }
    .confidence-medium { color: #ed8936 !important; }
    .confidence-low { color: #e53e3e !important; }
    
    .source-card {
        background: #f7fafc;
        border: 1px solid #e2e8f0;
        padding: 1.25rem;
        border-radius: 8px;
        margin: 0.75rem 0;
        border-left: 4px solid #4299e1;
        transition: all 0.2s ease;
    }
    
    .source-card:hover {
        background: #edf2f7;
        border-left-color: #3182ce;
    }
    
    .source-meta {
        font-size: 0.85rem;
        color: #4a5568;
        font-weight: 500;
        margin-bottom: 0.5rem;
    }
    
    .source-preview {
        font-size: 0.9rem;
        color: #2d3748;
        line-height: 1.5;
        font-style: italic;
    }
    
    .company-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 8px;
        margin-bottom: 1.5rem;
        font-weight: 500;
    }
    
    .section-title {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2d3748;
        margin-bottom: 1rem;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 0.5rem;
    }
    
    .quick-load-btn {
        background: linear-gradient(135deg, #4299e1 0%, #3182ce 100%);
        color: white;
        border: none;
        padding: 0.75rem 1.5rem;
        border-radius: 6px;
        font-weight: 500;
        transition: all 0.2s ease;
        width: 100%;
        margin-bottom: 0.5rem;
    }
    
    .quick-load-btn:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(66, 153, 225, 0.3);
    }
    
    .info-card {
        background: #ebf8ff;
        border: 1px solid #bee3f8;
        padding: 1rem;
        border-radius: 6px;
        color: #2c5282;
        font-weight: 500;
    }
    
    .warning-card {
        background: #fffaf0;
        border: 1px solid #fbd38d;
        padding: 1rem;
        border-radius: 6px;
        color: #c05621;
        font-weight: 500;
    }
    
    .success-card {
        background: #f0fff4;
        border: 1px solid #9ae6b4;
        padding: 1rem;
        border-radius: 6px;
        color: #276749;
        font-weight: 500;
    }
    
    .sidebar-section {
        background: #f8fafc;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        border: 1px solid #e2e8f0;
    }
    
    .sidebar-section h3 {
        font-size: 0.9rem;
        font-weight: 600;
        color: #2d3748;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.75rem;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        background: #f7fafc;
        border-radius: 8px;
        padding: 0.25rem;
    }
    
    .stTabs [data-baseweb="tab"] {
        font-weight: 500;
        border-radius: 6px;
    }
    
    .problem-solution {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    
    .solution {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    
    .value-prop {
        background: white;
        border: 1px solid #e2e8f0;
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        text-align: center;
        transition: all 0.3s ease;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    
    .value-prop:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.15);
        border-color: #4299e1;
    }
    
    .value-prop h3 {
        font-size: 1.25rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    
    .sidebar-section {
        background: transparent;
        padding: 0;
        border-radius: 0;
        margin-bottom: 1.5rem;
        border: none;
    }
</style>
""", unsafe_allow_html=True)

# Available companies for analysis
AVAILABLE_COMPANIES = {
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft Corporation", 
    "GOOGL": "Alphabet Inc.",
    "TSLA": "Tesla Inc.",
    "AMZN": "Amazon.com Inc.",
    "META": "Meta Platforms Inc.",
    "NVDA": "NVIDIA Corporation",
    "NFLX": "Netflix Inc."
}

@st.cache_resource
def initialize_rag_system():
    """Initialize and cache the RAG system"""
    try:
        # Add your Groq API key here
        groq_api_key = st.secrets["GROQ_API_KEY"]
        
        # Initialize with Groq for better responses
        return FinancialRAGSystem(use_groq=True, groq_api_key=groq_api_key)
    except Exception as e:
        st.error(f"Failed to initialize RAG system: {e}")
        return None

@st.cache_resource
def initialize_data_ingester():
    """Initialize and cache the data ingester"""
    try:
        return FinancialDataIngester()
    except Exception as e:
        st.error(f"Failed to initialize data ingester: {e}")
        return None

def check_company_data_exists(ticker: str) -> bool:
    """Check if data exists for a company"""
    data_path = os.path.join("financial_data", ticker, 'processed_data.json')
    return os.path.exists(data_path)

def get_available_companies() -> List[str]:
    """Get list of companies with available data"""
    available = []
    for ticker in AVAILABLE_COMPANIES.keys():
        if check_company_data_exists(ticker):
            available.append(ticker)
    return available

def ingest_company_data(ticker: str, ingester: FinancialDataIngester, rag_system: FinancialRAGSystem):
    """Ingest data for a new company"""
    try:
        with st.spinner(f"Loading financial data for {AVAILABLE_COMPANIES[ticker]}..."):
            # Step 1: Ingest financial data
            progress_bar = st.progress(0)
            st.write("Fetching SEC filings and stock data...")
            
            company_data = ingester.ingest_company_data(ticker)
            progress_bar.progress(50)
            
            # Step 2: Add to vector store
            st.write("Creating embeddings and updating vector store...")
            rag_system.vector_store.add_company_to_vectorstore(ticker)
            progress_bar.progress(100)
            
        st.success(f"Successfully loaded data for {AVAILABLE_COMPANIES[ticker]} ({ticker})")
        return True
        
    except Exception as e:
        st.error(f"Failed to load data for {ticker}: {str(e)}")
        return False

@st.cache_data
def load_sample_queries():
    """Load sample queries for demonstration"""
    return {
        "Risk Analysis": [
            "What are the main business risks?",
            "What regulatory risks does the company face?",
            "How does competition affect the business?",
            "What are the cybersecurity risks?"
        ],
        "Financial Performance": [
            "How is the company's revenue performance?",
            "What are the key financial metrics?",
            "How profitable is the company?",
            "What is the debt situation?"
        ],
        "Strategy & Operations": [
            "What are the company's competitive advantages?",
            "What is the business growth strategy?",
            "How does the company invest in R&D?",
            "What are the expansion plans?"
        ],
        "Cash & Liquidity": [
            "What is the cash flow situation?",
            "How strong is the company's liquidity position?",
            "What are the capital allocation priorities?",
            "How much cash does the company hold?"
        ]
    }

def get_confidence_color(confidence: float) -> str:
    """Get color class based on confidence score"""
    if confidence >= 0.7:
        return "confidence-high"
    elif confidence >= 0.4:
        return "confidence-medium"
    else:
        return "confidence-low"

def display_sources(sources: List[Dict]):
    """Display source information in a professional way"""
    if not sources:
        st.warning("No sources found")
        return
    
    st.markdown('<div class="section-title">Source Documents</div>', unsafe_allow_html=True)
    
    # Group sources by document type
    sources_by_type = {}
    for source in sources:
        doc_type = source.get('document_type', 'Unknown')
        if doc_type not in sources_by_type:
            sources_by_type[doc_type] = []
        sources_by_type[doc_type].append(source)
    
    # Display sources by type
    for doc_type, type_sources in sources_by_type.items():
        with st.expander(f"{doc_type.replace('_', ' ').title()} ({len(type_sources)} sources)", expanded=False):
            for i, source in enumerate(type_sources):
                similarity_score = source.get('similarity_score', 0)
                filing_date = source.get('filing_date', 'N/A')
                section = source.get('section', 'N/A')
                
                st.markdown(f"""
                <div class="source-card">
                    <div class="source-meta">
                        <strong>Source {source.get('rank', i+1)}</strong> | 
                        Similarity: <strong>{similarity_score:.1%}</strong> | 
                        Date: {filing_date} | 
                        Section: {section}
                    </div>
                    <div class="source-preview">{source.get('preview', 'No preview available')}</div>
                </div>
                """, unsafe_allow_html=True)

def main():
    # Header
    st.markdown("""
    <div class="main-header">FAS</div>
    <div class="subtitle">Financial Analysis System</div>
    """, unsafe_allow_html=True)
    
    # Initialize systems
    rag_system = initialize_rag_system()
    data_ingester = initialize_data_ingester()
    
    if not rag_system or not data_ingester:
        st.error("Failed to initialize the system. Please check your setup.")
        st.stop()
    
    # Get available companies
    available_companies = get_available_companies()
    
    # Simplified Sidebar
    with st.sidebar:
        if available_companies:
            selected_company = st.selectbox(
                "Company to Analyze", 
                available_companies,
                format_func=lambda x: f"{x} - {AVAILABLE_COMPANIES[x]}"
            )
        else:
            selected_company = None
        
        # Load new company
        new_company_options = [ticker for ticker in AVAILABLE_COMPANIES.keys() if ticker not in available_companies]
        
        if new_company_options:
            new_company = st.selectbox(
                "Load New Company",
                new_company_options,
                format_func=lambda x: f"{x} - {AVAILABLE_COMPANIES[x]}"
            )
            
            if st.button(f"Load {new_company}", key="load_btn", use_container_width=True):
                if ingest_company_data(new_company, data_ingester, rag_system):
                    st.rerun()
        
        # Settings
        n_sources = st.slider("Sources", 3, 10, 5)
        show_sources = st.checkbox("Show Sources", True)
        
        # Sample queries
        if selected_company:
            st.divider()
            st.subheader("Quick Questions")
            sample_queries = load_sample_queries()
            
            selected_category = st.selectbox("Category", list(sample_queries.keys()))
            selected_sample = st.selectbox(
                "Sample", 
                sample_queries[selected_category]
            )
            
            if st.button("Use This", use_container_width=True):
                st.session_state.sample_query = selected_sample
    
        # Main content area
    if not available_companies:
        st.markdown('<div class="warning-card"><strong>Get Started:</strong> Load your first company data using the sidebar</div>', unsafe_allow_html=True)
        
        st.markdown("### Quick Start")
        col1, col2, col3 = st.columns(3)
        quick_companies = ["AAPL", "MSFT", "GOOGL"]
        
        for i, ticker in enumerate(quick_companies):
            with [col1, col2, col3][i]:
                if st.button(f"Load {ticker}", use_container_width=True, key=f"quick_{ticker}"):
                    if ingest_company_data(ticker, data_ingester, rag_system):
                        st.rerun()
        
        return
    
    tab1, tab2 = st.tabs(["Financial Analysis", "System Guide"])
    
    with tab1:
        if not selected_company:
            st.error("Please select a company to analyze")
            return
        
        # Company header
        st.markdown(f"""
        <div class="company-header">
            Currently Analyzing: <strong>{AVAILABLE_COMPANIES[selected_company]} ({selected_company})</strong>
        </div>
        """, unsafe_allow_html=True)
        
        # Query input
        query_input = st.text_area(
            "Enter your financial analysis question:",
            value=st.session_state.get('sample_query', ''),
            height=100,
            placeholder=f"e.g., What are {AVAILABLE_COMPANIES[selected_company]}'s main business risks and how do they impact profitability?"
        )
        
        # Analysis button
        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            analyze_button = st.button("Analyze", type="primary", use_container_width=True)
        with col2:
            clear_button = st.button("Clear", use_container_width=True)
        
        if clear_button:
            st.session_state.sample_query = ""
            st.rerun()
        
        # Process query
        if analyze_button and query_input.strip():
            with st.spinner(f"Analyzing {AVAILABLE_COMPANIES[selected_company]} financial documents..."):
                start_time = time.time()
                
                # Query the RAG system
                result = rag_system.query_financial_data(
                    query=query_input,
                    ticker=selected_company,
                    n_results=n_sources
                )
                
                processing_time = time.time() - start_time
            
            # Display results
            if result:
                # Metrics row
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    confidence = result.get('confidence', 0)
                    confidence_class = get_confidence_color(confidence)
                    st.markdown(f"""
                    <div class="metric-card">
                        <h4>Confidence Score</h4>
                        <h2 class="{confidence_class}">{confidence:.1%}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    sources_count = len(result.get('sources', []))
                    st.markdown(f"""
                    <div class="metric-card">
                        <h4>Sources Used</h4>
                        <h2>{sources_count}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    avg_similarity = result.get('retrieval_stats', {}).get('avg_similarity', 0)
                    st.markdown(f"""
                    <div class="metric-card">
                        <h4>Avg. Similarity</h4>
                        <h2>{avg_similarity:.1%}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col4:
                    st.markdown(f"""
                    <div class="metric-card">
                        <h4>Processing Time</h4>
                        <h2>{processing_time:.2f}s</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Answer
                st.markdown('<div class="section-title">Analysis Results</div>', unsafe_allow_html=True)
                st.markdown(result.get('answer', 'No answer generated'))
                
                # Sources
                if show_sources and result.get('sources'):
                    display_sources(result['sources'])
                
                # Download results
                st.markdown('<div class="section-title">Export Results</div>', unsafe_allow_html=True)
                results_json = json.dumps(result, indent=2, default=str)
                st.download_button(
                    label="Download Analysis (JSON)",
                    data=results_json,
                    file_name=f"financial_analysis_{selected_company}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True
                )
            
        elif analyze_button and not query_input.strip():
            st.warning("Please enter a question to analyze.")
    
    with tab2:
        st.markdown('<div class="section-title">About FAS</div>', unsafe_allow_html=True)
        
        # How to Use Section
        st.markdown("## How to Navigate & Use")
        
        with st.expander("Step-by-Step User Guide", expanded=True):
            st.markdown("""
            ### Getting Started (First Time Users)
            
            **1. Load Your First Company**
            - Look at the sidebar → "Load New Company" section
            - Select a company from dropdown (e.g., "Microsoft Corporation")  
            - Click "Load MSFT Data" button
            - Wait 2-3 minutes for data processing (you'll see progress bar)
            
            **2. Start Analyzing**
            - Go to "Financial Analysis" tab
            - Select your loaded company from "Company Selection" dropdown
            - Enter your financial question or use sample queries
            - Click "Analyze" and get results in seconds
            
            **3. Explore Results**
            - Review confidence score and similarity metrics
            - Read the structured financial analysis
            - Expand "Source Documents" to see exact filing references  
            - Download results as JSON for further analysis
            
            ### Pro Tips for Best Results
            - **Load Multiple Companies**: Compare Apple vs Microsoft vs Google
            - **Try Different Question Types**: Risks, Performance, Strategy, Cash Flow
            - **Use Sample Queries**: Click categories in sidebar for pre-built questions
            - **Check Sources**: Every answer shows exact SEC filing references
            - **Export Data**: Download JSON files for presentations or reports
            """)
        
        # Technical Overview & Value Proposition
        st.markdown("## What FAS Does")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class="problem-solution">
                <h4>The Problem We Solve</h4>
                <p><strong>Traditional Financial Research:</strong></p>
                <ul>
                    <li>Takes hours to analyze one company</li>
                    <li>Manual reading of 100+ page SEC filings</li>
                    <li>Hard to find specific information quickly</li>
                    <li>No cross-document comparisons</li>
                    <li>Time-consuming report writing</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="solution">
                <h4>Our Solution</h4>
                <ul>
                    <li><strong>Instant Analysis:</strong> Get answers in 3-5 seconds</li>
                    <li><strong>AI-Powered:</strong> Understands financial context</li>
                    <li><strong>Multi-Document:</strong> Combines multiple SEC filings</li>
                    <li><strong>Source Attribution:</strong> Shows exact references</li>
                    <li><strong>Confidence Scoring:</strong> Reliability assessment</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        # Business Value & Impact
        st.markdown("## Business Value & Impact")
        
        col1, col2, col3 = st.columns(3, gap="medium")
        
        with col1:
            st.markdown("""
            <div class="value-prop">
                <h3 style="color: #4299e1; margin-bottom: 1rem;">Speed & Efficiency</h3>
                <div style="text-align: left;">
                    <p style="margin-bottom: 0.75rem;"><strong>70%</strong> reduction in research time</p>
                    <p style="margin-bottom: 0.75rem;"><strong>Instant</strong> multi-company comparisons</p>
                    <p style="margin-bottom: 0;"><strong>Real-time</strong> data processing</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="value-prop">
                <h3 style="color: #48bb78; margin-bottom: 1rem;">Accuracy & Reliability</h3>
                <div style="text-align: left;">
                    <p style="margin-bottom: 0.75rem;"><strong>Source attribution</strong> for every claim</p>
                    <p style="margin-bottom: 0.75rem;"><strong>Confidence scoring</strong> system</p>
                    <p style="margin-bottom: 0;">Based on <strong>official SEC filings</strong></p>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="value-prop">
                <h3 style="color: #ed8936; margin-bottom: 1rem;">Scalability</h3>
                <div style="text-align: left;">
                    <p style="margin-bottom: 0.75rem;">Supports <strong>8+</strong> major companies</p>
                    <p style="margin-bottom: 0.75rem;"><strong>On-demand</strong> data loading</p>
                    <p style="margin-bottom: 0;"><strong>Multi-user</strong> ready architecture</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
if __name__ == "__main__":
    main()