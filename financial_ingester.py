import requests
import pandas as pd
import yfinance as yf
from bs4 import BeautifulSoup
import re
import os
from datetime import datetime, timedelta
import json
import time
from typing import List, Dict, Any
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FinancialDataIngester:
    def __init__(self, data_dir: str = "financial_data"):
        self.data_dir = data_dir
        self.companies = {
            "AAPL": "Apple Inc.",
            "MSFT": "Microsoft Corporation", 
            "GOOGL": "Alphabet Inc.",
            "TSLA": "Tesla Inc.",
            "AMZN": "Amazon.com Inc."
        }
        self.headers = {
            'User-Agent': 'research@fas-demo.com'  
        }
        
        # Create data directory
        os.makedirs(data_dir, exist_ok=True)
        
    def get_company_cik(self, ticker: str) -> str:
        """Get CIK number for a company ticker"""
        cik_mapping = {
            "AAPL": "0000320193",
            "MSFT": "0000789019", 
            "GOOGL": "0001652044",
            "TSLA": "0001318605",
            "AMZN": "0001018724"
        }
        return cik_mapping.get(ticker)
    
    def fetch_sec_filings(self, ticker: str, filing_type: str = "10-K", limit: int = 3) -> List[Dict]:
        """Fetch SEC filings for a company"""
        cik = self.get_company_cik(ticker)
        if not cik:
            logger.error(f"CIK not found for ticker {ticker}")
            return []
        
        # SEC API endpoint
        url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        
        try:
            response = requests.get(url, headers=self.headers)
            response.raise_for_status()
            data = response.json()
            
            filings = []
            recent_filings = data.get('filings', {}).get('recent', {})
            
            forms = recent_filings.get('form', [])
            dates = recent_filings.get('filingDate', [])
            accession_numbers = recent_filings.get('accessionNumber', [])
            
            count = 0
            for i, form in enumerate(forms):
                if form == filing_type and count < limit:
                    filing = {
                        'ticker': ticker,
                        'form': form,
                        'filing_date': dates[i],
                        'accession_number': accession_numbers[i],
                        'url': f"https://www.sec.gov/Archives/edgar/data/{cik.lstrip('0')}/{accession_numbers[i].replace('-', '')}/{accession_numbers[i]}-index.htm"
                    }
                    filings.append(filing)
                    count += 1
                    
            logger.info(f"Found {len(filings)} {filing_type} filings for {ticker}")
            return filings
            
        except Exception as e:
            logger.error(f"Error fetching SEC data for {ticker}: {str(e)}")
            return []
    
    def extract_filing_text(self, filing: Dict) -> str:
        """Extract text content from SEC filing"""
        try:
            # Get the main filing document
            accession = filing['accession_number'].replace('-', '')
            cik = self.get_company_cik(filing['ticker']).lstrip('0')
            
            # Try to find the main document
            doc_url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{filing['accession_number']}.txt"
            
            response = requests.get(doc_url, headers=self.headers)
            response.raise_for_status()
            
            # Parse HTML content
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.extract()
                
            # Get text content
            text = soup.get_text()
            
            # Clean up text
            text = re.sub(r'\n\s*\n', '\n\n', text)
            text = re.sub(r'\s+', ' ', text)
            
            logger.info(f"Extracted {len(text)} characters from {filing['ticker']} {filing['form']}")
            return text
            
        except Exception as e:
            logger.error(f"Error extracting text from filing: {str(e)}")
            return ""
    
    def get_stock_data(self, ticker: str, period: str = "1y") -> pd.DataFrame:
        """Fetch stock price data using yfinance"""
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period=period)
            
            # Add some calculated metrics
            hist['Returns'] = hist['Close'].pct_change()
            hist['Volatility'] = hist['Returns'].rolling(window=30).std()
            hist['MA_50'] = hist['Close'].rolling(window=50).mean()
            hist['MA_200'] = hist['Close'].rolling(window=200).mean()
            
            logger.info(f"Fetched {len(hist)} days of stock data for {ticker}")
            return hist
            
        except Exception as e:
            logger.error(f"Error fetching stock data for {ticker}: {str(e)}")
            return pd.DataFrame()
    
    def get_company_info(self, ticker: str) -> Dict:
        """Get company information and key metrics"""
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            # Extract key financial metrics
            key_metrics = {
                'ticker': ticker,
                'company_name': info.get('longName', ''),
                'sector': info.get('sector', ''),
                'industry': info.get('industry', ''),
                'market_cap': info.get('marketCap', 0),
                'revenue': info.get('totalRevenue', 0),
                'profit_margin': info.get('profitMargins', 0),
                'pe_ratio': info.get('trailingPE', 0),
                'debt_to_equity': info.get('debtToEquity', 0),
                'current_ratio': info.get('currentRatio', 0),
                'description': info.get('longBusinessSummary', '')
            }
            
            logger.info(f"Fetched company info for {ticker}")
            return key_metrics
            
        except Exception as e:
            logger.error(f"Error fetching company info for {ticker}: {str(e)}")
            return {}
    
    def chunk_document(self, text: str, chunk_size: int = 1500, overlap: int = 200) -> List[Dict]:
        """Chunk document text for vector storage"""
        chunks = []
        
        # Try to split by sections first (for SEC filings)
        section_patterns = [
            r'ITEM\s+\d+[A-Z]*\.?\s+[A-Z][^.]*',
            r'Part\s+[IVX]+\s*[-–]\s*[A-Z][^.]*',
            r'\n\s*\d+\.\s+[A-Z][^.]*\n'
        ]
        
        sections = []
        current_pos = 0
        
        for pattern in section_patterns:
            matches = list(re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE))
            for match in matches:
                if match.start() > current_pos:
                    section_text = text[current_pos:match.end()].strip()
                    if len(section_text) > 100:  # Minimum section length
                        sections.append({
                            'text': section_text,
                            'section_title': match.group().strip()
                        })
                    current_pos = match.end()
        
        # If no sections found, do simple chunking
        if not sections:
            words = text.split()
            for i in range(0, len(words), chunk_size - overlap):
                chunk_text = ' '.join(words[i:i + chunk_size])
                chunks.append({
                    'text': chunk_text,
                    'section_title': f'Chunk {len(chunks) + 1}'
                })
        else:
            chunks = sections
            
        logger.info(f"Created {len(chunks)} chunks from document")
        return chunks
    
    def save_data(self, ticker: str, data: Dict):
        """Save processed data to files"""
        ticker_dir = os.path.join(self.data_dir, ticker)
        os.makedirs(ticker_dir, exist_ok=True)
        
        # Save as JSON
        with open(os.path.join(ticker_dir, 'processed_data.json'), 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.info(f"Saved data for {ticker} to {ticker_dir}")
    
    def ingest_company_data(self, ticker: str) -> Dict:
        """Main method to ingest all data for a company"""
        logger.info(f"Starting data ingestion for {ticker}")
        
        company_data = {
            'ticker': ticker,
            'ingestion_date': datetime.now().isoformat(),
            'company_info': {},
            'stock_data': {},
            'filings': []
        }
        
        # Get company info
        company_data['company_info'] = self.get_company_info(ticker)
        
        # Get stock data
        stock_df = self.get_stock_data(ticker)
        if not stock_df.empty:
            company_data['stock_data'] = {
                'latest_price': float(stock_df['Close'].iloc[-1]),
                'price_change_1m': float(stock_df['Close'].pct_change(30).iloc[-1]),
                'volatility_30d': float(stock_df['Volatility'].iloc[-1]),
                'data_points': len(stock_df)
            }
        
        # Get SEC filings
        filings = self.fetch_sec_filings(ticker)
        
        for filing in filings[:2]:  # Limit to 2 filings for speed
            logger.info(f"Processing {filing['form']} filed on {filing['filing_date']}")
            
            # Extract text content
            text = self.extract_filing_text(filing)
            if text:
                # Chunk the document
                chunks = self.chunk_document(text)
                
                filing_data = {
                    'metadata': filing,
                    'text_length': len(text),
                    'chunks': chunks[:10],  # Limit chunks for demo
                    'total_chunks': len(chunks)
                }
                
                company_data['filings'].append(filing_data)
                
            # Rate limiting
            time.sleep(1)
        
        # Save the data
        self.save_data(ticker, company_data)
        
        logger.info(f"Completed data ingestion for {ticker}")
        return company_data

# Usage example
if __name__ == "__main__":
    ingester = FinancialDataIngester()
    
    # Test with Apple
    apple_data = ingester.ingest_company_data("AAPL")
    
    # Print summary
    print(f"\nIngestion Summary for AAPL:")
    print(f"Company: {apple_data['company_info'].get('company_name', 'N/A')}")
    print(f"Latest Price: ${apple_data['stock_data'].get('latest_price', 0):.2f}")
    print(f"Filings Processed: {len(apple_data['filings'])}")
    
    total_chunks = sum(filing.get('total_chunks', 0) for filing in apple_data['filings'])
    print(f"Total Text Chunks: {total_chunks}")