import requests
from bs4 import BeautifulSoup
import csv
import time
import logging
from urllib.parse import urlparse, urljoin
import re
import google.generativeai as genai
from typing import List, Dict, Optional, Tuple
import json
import os
from dataclasses import dataclass

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('niche_analyzer.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

@dataclass
class CompanyData:
    name: str
    url: str
    niche: str = ""
    sub_niches: List[str] = None
    status: str = "pending"
    error_message: str = ""
    
    def __post_init__(self):
        if self.sub_niches is None:
            self.sub_niches = []

class GeminiNicheAnalyzer:
    def __init__(self, api_key: str, model_name: str = "gemini-2.5-flash"):
        """
        Initialize the Gemini Niche Analyzer
        
        Args:
            api_key (str): Google Gemini API key
            model_name (str): Gemini model name
        """
        self.api_key = api_key
        self.model_name = model_name
        
        # Configure Gemini API
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)
        
        # Request settings
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        }
        self.timeout = 30
        self.max_retries = 3
        self.retry_delay = 2
        
        # HTML processing settings
        self.unwanted_tags = [
            'script', 'style', 'nav', 'footer', 'header', 'aside',
            'noscript', 'iframe', 'object', 'embed', 'link', 'meta'
        ]
        self.max_content_length = 8000  # Limit content for API
        
    def read_companies_from_file(self, file_path: str) -> List[CompanyData]:
        """
        Read companies from a text file
        Expected format: company_name,url (one per line)
        """
        companies = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                for line_num, line in enumerate(file, 1):
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    
                    # Handle different formats
                    if ',' in line:
                        parts = line.split(',', 1)
                        name = parts[0].strip()
                        url = parts[1].strip()
                    else:
                        # If only URL is provided, extract domain as name
                        url = line.strip()
                        name = self.extract_domain_name(url)
                    
                    # Validate URL
                    if not url.startswith(('http://', 'https://')):
                        url = 'https://' + url
                    
                    companies.append(CompanyData(name=name, url=url))
                    logger.info(f"Added company: {name} - {url}")
                    
        except FileNotFoundError:
            logger.error(f"File {file_path} not found")
            raise
        except Exception as e:
            logger.error(f"Error reading file {file_path}: {str(e)}")
            raise
            
        logger.info(f"Loaded {len(companies)} companies from {file_path}")
        return companies
    
    def extract_domain_name(self, url: str) -> str:
        """Extract a clean domain name from URL"""
        try:
            parsed = urlparse(url)
            domain = parsed.netloc.lower()
            # Remove www. and common prefixes
            domain = re.sub(r'^www\.', '', domain)
            # Take the main domain name
            domain_parts = domain.split('.')
            if len(domain_parts) >= 2:
                return domain_parts[-2].capitalize()
            return domain.capitalize()
        except:
            return "Unknown"
    
    def fetch_webpage_content(self, url: str) -> Optional[str]:
        """
        Fetch and parse webpage content, removing unwanted HTML tags
        """
        for attempt in range(self.max_retries):
            try:
                logger.info(f"Fetching content from: {url} (attempt {attempt + 1})")
                
                response = requests.get(
                    url, 
                    headers=self.headers, 
                    timeout=self.timeout,
                    allow_redirects=True
                )
                response.raise_for_status()
                
                # Parse HTML
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # Remove unwanted tags
                for tag in self.unwanted_tags:
                    for element in soup.find_all(tag):
                        element.decompose()
                
                # Extract meaningful content
                content_parts = []
                
                # Get title
                title = soup.find('title')
                if title:
                    content_parts.append(f"Title: {title.get_text().strip()}")
                
                # Get meta description
                meta_desc = soup.find('meta', attrs={'name': 'description'})
                if meta_desc and meta_desc.get('content'):
                    content_parts.append(f"Description: {meta_desc['content'].strip()}")
                
                # Get main content areas
                main_content = soup.find('main') or soup.find('article') or soup.find('div', class_=re.compile(r'content|main'))
                if main_content:
                    content_parts.append(f"Main Content: {main_content.get_text(separator=' ', strip=True)}")
                else:
                    # Fallback to body text
                    body = soup.find('body')
                    if body:
                        content_parts.append(f"Body Content: {body.get_text(separator=' ', strip=True)}")
                
                # Get headings
                headings = []
                for tag in ['h1', 'h2', 'h3']:
                    for heading in soup.find_all(tag):
                        headings.append(heading.get_text().strip())
                if headings:
                    content_parts.append(f"Headings: {' | '.join(headings)}")
                
                # Combine and clean content
                full_content = '\n\n'.join(content_parts)
                full_content = re.sub(r'\s+', ' ', full_content)  # Normalize whitespace
                full_content = full_content[:self.max_content_length]  # Limit length
                
                logger.info(f"Successfully fetched content from {url} ({len(full_content)} characters)")
                return full_content
                
            except requests.exceptions.RequestException as e:
                logger.warning(f"Request failed for {url} (attempt {attempt + 1}): {str(e)}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    logger.error(f"Failed to fetch {url} after {self.max_retries} attempts")
                    return None
            except Exception as e:
                logger.error(f"Unexpected error fetching {url}: {str(e)}")
                return None
    
    def analyze_company_niche(self, company_name: str, content: str) -> Tuple[str, List[str]]:
        """
        Use Gemini API to analyze company content and determine niche and sub-niches
        """
        # Truncate content if too long to avoid safety issues
        max_content_for_analysis = 4000
        if len(content) > max_content_for_analysis:
            content = content[:max_content_for_analysis] + "..."
        
        # Clean content to avoid potential issues
        content = re.sub(r'[^\w\s\.\,\:\;\-\(\)]', ' ', content)
        content = re.sub(r'\s+', ' ', content).strip()
        
        prompt = f"""
        Analyze this company's business focus and categorize it:

        Company: {company_name}
        Content: {content}

        Provide:
        1. Primary business category
        2. 3-5 specific sub-categories or services

        Return JSON format:
        {{
            "primary_niche": "Business Category",
            "sub_niches": ["Service 1", "Service 2", "Service 3"]
        }}
        """
        
        try:
            logger.info(f"Analyzing niche for {company_name}")
            
            # Configure safety settings to be more permissive
            safety_settings = [
                {
                    "category": "HARM_CATEGORY_HARASSMENT",
                    "threshold": "BLOCK_NONE",
                },
                {
                    "category": "HARM_CATEGORY_HATE_SPEECH",
                    "threshold": "BLOCK_NONE",
                },
                {
                    "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                    "threshold": "BLOCK_NONE",
                },
                {
                    "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                    "threshold": "BLOCK_NONE",
                },
            ]
            
            # Generate content with Gemini
            response = self.model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.1,
                    max_output_tokens=300,
                    top_p=0.9,
                    top_k=40
                ),
                safety_settings=safety_settings
            )
            
            # Check if response was blocked
            if hasattr(response, 'prompt_feedback'):
                if response.prompt_feedback.block_reason:
                    logger.warning(f"Prompt blocked for {company_name}: {response.prompt_feedback.block_reason}")
                    return self._fallback_analysis(company_name, content)
            
            # Check finish reason
            if response.candidates and response.candidates[0].finish_reason != 1:
                finish_reason = response.candidates[0].finish_reason
                logger.warning(f"Response incomplete for {company_name}, finish_reason: {finish_reason}")
                
                # Try fallback analysis
                return self._fallback_analysis(company_name, content)
            
            # Extract and parse JSON response
            if hasattr(response, 'text') and response.text:
                response_text = response.text.strip()
                logger.info(f"Raw Gemini response for {company_name}: {response_text[:200]}...")
                
                # Try to extract JSON from response
                json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
                if json_match:
                    json_text = json_match.group()
                    result = json.loads(json_text)
                    
                    primary_niche = result.get('primary_niche', 'Unknown')
                    sub_niches = result.get('sub_niches', [])
                    
                    # Ensure sub_niches is a list
                    if not isinstance(sub_niches, list):
                        sub_niches = [str(sub_niches)]
                    
                    logger.info(f"Successfully analyzed {company_name}: {primary_niche} | {sub_niches}")
                    return primary_niche, sub_niches
                else:
                    logger.warning(f"No JSON found in response for {company_name}")
                    return self._fallback_analysis(company_name, content)
            else:
                logger.warning(f"No text in response for {company_name}")
                return self._fallback_analysis(company_name, content)
                
        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing error for {company_name}: {str(e)}")
            return "JSON Parse Error", ["Invalid response format"]
        except Exception as e:
            logger.error(f"Gemini API error for {company_name}: {str(e)}")
            return self._fallback_analysis(company_name, content)
    
    def _fallback_analysis(self, company_name: str, content: str) -> Tuple[str, List[str]]:
        """
        Fallback analysis using simple keyword matching when Gemini API fails
        """
        logger.info(f"Using fallback analysis for {company_name}")
        
        content_lower = content.lower()
        
        # Define industry keywords
        industry_keywords = {
            "Technology": ["software", "app", "tech", "digital", "platform", "system", "development", "coding", "programming", "ai", "artificial intelligence", "machine learning"],
            "E-commerce": ["shop", "store", "buy", "sell", "product", "cart", "checkout", "ecommerce", "marketplace", "retail"],
            "Marketing": ["marketing", "advertising", "seo", "social media", "campaign", "brand", "promotion", "analytics"],
            "Consulting": ["consulting", "consultant", "advisory", "strategy", "business", "management", "professional services"],
            "Healthcare": ["health", "medical", "healthcare", "clinic", "hospital", "doctor", "patient", "medicine"],
            "Finance": ["finance", "financial", "bank", "investment", "accounting", "insurance", "loan", "credit"],
            "Education": ["education", "learning", "training", "course", "student", "teacher", "school", "university"],
            "Design": ["design", "creative", "graphic", "web design", "ui", "ux", "branding", "visual"],
            "Real Estate": ["real estate", "property", "housing", "rental", "lease", "home", "apartment"],
            "Food": ["food", "restaurant", "catering", "cooking", "recipe", "nutrition", "dining"]
        }
        
        # Find matching industry
        best_match = "Business Services"
        max_matches = 0
        
        for industry, keywords in industry_keywords.items():
            matches = sum(1 for keyword in keywords if keyword in content_lower)
            if matches > max_matches:
                max_matches = matches
                best_match = industry
        
        # Generate sub-niches based on content
        sub_niches = []
        if "web" in content_lower or "website" in content_lower:
            sub_niches.append("Web Development")
        if "mobile" in content_lower or "app" in content_lower:
            sub_niches.append("Mobile Applications")
        if "seo" in content_lower:
            sub_niches.append("Search Engine Optimization")
        if "design" in content_lower:
            sub_niches.append("Design Services")
        if "consulting" in content_lower:
            sub_niches.append("Business Consulting")
        
        if not sub_niches:
            sub_niches = ["General Services", "Business Solutions"]
        
        logger.info(f"Fallback analysis for {company_name}: {best_match} | {sub_niches}")
        return best_match, sub_niches
    
    def process_companies(self, companies: List[CompanyData]) -> List[CompanyData]:
        """
        Process all companies and analyze their niches
        """
        processed_companies = []
        
        for i, company in enumerate(companies, 1):
            logger.info(f"Processing company {i}/{len(companies)}: {company.name}")
            
            try:
                # Fetch webpage content
                content = self.fetch_webpage_content(company.url)
                
                if content:
                    # Analyze with Gemini
                    primary_niche, sub_niches = self.analyze_company_niche(company.name, content)
                    
                    company.niche = primary_niche
                    company.sub_niches = sub_niches
                    company.status = "completed"
                    
                    logger.info(f"✅ Completed {company.name}: {primary_niche}")
                else:
                    company.status = "failed"
                    company.error_message = "Failed to fetch website content"
                    logger.warning(f"❌ Failed to fetch content for {company.name}")
                
            except Exception as e:
                company.status = "error"
                company.error_message = str(e)
                logger.error(f"❌ Error processing {company.name}: {str(e)}")
            
            processed_companies.append(company)
            
            # Add delay between requests to be respectful
            if i < len(companies):
                time.sleep(1)
        
        return processed_companies
    
    def save_results_to_csv(self, companies: List[CompanyData], output_file: str = 'company_niches.csv'):
        """
        Save results to CSV file
        """
        try:
            with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
                fieldnames = ['company_name', 'website_url', 'primary_niche', 'sub_niches', 'status', 'error_message']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                
                writer.writeheader()
                
                for company in companies:
                    writer.writerow({
                        'company_name': company.name,
                        'website_url': company.url,
                        'primary_niche': company.niche,
                        'sub_niches': ', '.join(company.sub_niches) if company.sub_niches else '',
                        'status': company.status,
                        'error_message': company.error_message
                    })
            
            logger.info(f"✅ Results saved to {output_file}")
            
            # Print summary
            completed = sum(1 for c in companies if c.status == "completed")
            failed = len(companies) - completed
            
            print(f"\n🎯 ANALYSIS COMPLETE!")
            print(f"📊 Total companies: {len(companies)}")
            print(f"✅ Successfully analyzed: {completed}")
            print(f"❌ Failed: {failed}")
            print(f"💾 Results saved to: {output_file}")
            
        except Exception as e:
            logger.error(f"Error saving results to CSV: {str(e)}")
            raise

def main():
    """
    Main function to run the niche analyzer
    """
    print("🚀 Gemini 2.0 Company Niche Analyzer")
    print("=" * 50)
    
    # Configuration
    API_KEY = input("Enter your Gemini API key: ").strip()
    if not API_KEY:
        print("❌ API key is required!")
        return
    
    INPUT_FILE = input("Enter companies file path (default: company.txt): ").strip() or "company.txt"
    OUTPUT_FILE = input("Enter output CSV file path (default: company_niches.csv): ").strip() or "company_niches.csv"
    
    try:
        # Initialize analyzer
        analyzer = GeminiNicheAnalyzer(api_key=API_KEY)
        
        # Read companies
        companies = analyzer.read_companies_from_file(INPUT_FILE)
        
        if not companies:
            print("❌ No companies found in the input file!")
            return
        
        print(f"📋 Found {len(companies)} companies to analyze")
        
        # Process companies
        print("\n🔍 Starting analysis...")
        processed_companies = analyzer.process_companies(companies)
        
        # Save results
        analyzer.save_results_to_csv(processed_companies, OUTPUT_FILE)
        
    except FileNotFoundError:
        print(f"❌ File {INPUT_FILE} not found!")
        print("Create a file with companies in format: company_name,website_url")
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        logger.error(f"Main execution error: {str(e)}")

if __name__ == "__main__":
    main()
