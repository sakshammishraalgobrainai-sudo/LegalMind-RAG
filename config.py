"""
Configuration file for AI Legal Assistant
Manages all API keys, settings, and system configurations - FIXED STRICT FALLBACK LOGIC
"""

import os
from dotenv import load_dotenv
from typing import Dict, Any

# Load environment variables from .env file
load_dotenv()

class Config:
    """Configuration class for the legal assistant system"""
    
    # API Keys - Get from environment variables
    COHERE_API_KEY = os.getenv('COHERE_API_KEY', '')
    TAVILY_API_KEY = os.getenv('TAVILY_API_KEY', '')
    
    # Document Processing Settings
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    MAX_DOCUMENT_SIZE_MB = 50
    SUPPORTED_FORMATS = ['.pdf', '.docx', '.txt']
    
    # Vector Database Settings
    VECTOR_DB_PATH = './data/vector_db'
    EMBEDDING_MODEL = 'embed-english-v3.0'  # Cohere embedding model
    VECTOR_DIMENSION = 1024  # Cohere embedding dimension
    
    # LLM Settings
    COHERE_MODEL = 'command-r'  # Free Cohere model
    MAX_TOKENS = 1500
    TEMPERATURE = 0.3
    
    # RAG Pipeline Settings - MUCH STRICTER THRESHOLDS FOR PROPER FALLBACK
    RETRIEVAL_K = 5  # Number of chunks to retrieve
    
    # FAISS L2 Distance Thresholds (lower = more similar) - MUCH STRICTER
    SIMILARITY_THRESHOLD = 1.2  # Maximum distance to consider relevant (MUCH STRICTER than 2.5)
    STRICT_SIMILARITY_THRESHOLD = 0.3  # Very similar documents
    
    # Confidence thresholds for L2 distances (NUMERIC VALUES) - MUCH STRICTER
    CONFIDENCE_THRESHOLDS = {
        'high': 0.6,     # Distance <= 0.6 = high confidence (very similar)
        'medium': 0.9,   # Distance <= 0.9 = medium confidence  
        'low': 1.2       # Distance <= 1.2 = low confidence
        # Distance > 1.2 = use web search fallback (not relevant enough)
    }
    
    # Additional relevance checks for better fallback logic
    MIN_RELEVANT_CHUNKS = 1  # Minimum chunks needed to use document context
    RELEVANCE_SCORE_THRESHOLD = 0.5  # Additional relevance check
    
    # Keyword matching for document relevance (additional check)
    LEGAL_KEYWORDS = [
        'contract', 'agreement', 'liability', 'lawsuit', 'court', 'legal',
        'law', 'attorney', 'lawyer', 'judge', 'case', 'statute', 'regulation',
        'rights', 'obligation', 'breach', 'damages', 'penalty', 'clause',
        'provision', 'terms', 'conditions', 'license', 'permit', 'compliance'
    ]
    
    # Web Search Fallback Settings
    WEB_SEARCH_MAX_RESULTS = 5
    WEB_SEARCH_TIMEOUT = 10
    
    # Session Management
    SESSION_TIMEOUT_MINUTES = 30
    MAX_MEMORY_MESSAGES = 10
    
    # Flask Settings
    FLASK_HOST = '127.0.0.1'
    FLASK_PORT = 5000
    FLASK_DEBUG = True
    UPLOAD_FOLDER = './uploads'
    
    # Response Origins
    RESPONSE_ORIGINS = {
        'document': 'Document',
        'web': 'Web Search',
        'llm': 'LLM Knowledge'
    }

    @classmethod
    def validate_config(cls) -> list:
        """Validate configuration and return any missing requirements"""
        missing = []
        
        if not cls.COHERE_API_KEY:
            missing.append('COHERE_API_KEY')
        if not cls.TAVILY_API_KEY:
            missing.append('TAVILY_API_KEY (for web search fallback)')
            
        # Create necessary directories
        os.makedirs(cls.VECTOR_DB_PATH, exist_ok=True)
        os.makedirs(cls.UPLOAD_FOLDER, exist_ok=True)
        
        return missing

    @classmethod
    def get_llm_params(cls) -> Dict[str, Any]:
        """Get LLM parameters for Cohere"""
        return {
            'model': cls.COHERE_MODEL,
            'max_tokens': cls.MAX_TOKENS,
            'temperature': cls.TEMPERATURE,
            'cohere_api_key': cls.COHERE_API_KEY
        }
    
    @classmethod
    def get_embedding_params(cls) -> Dict[str, Any]:
        """Get embedding parameters for Cohere"""
        return {
            'model': cls.EMBEDDING_MODEL,
            'cohere_api_key': cls.COHERE_API_KEY
        }

# Environment file template
ENV_TEMPLATE = """
# Cohere API Key (Get from https://dashboard.cohere.ai/)
COHERE_API_KEY=your_cohere_api_key_here

# Tavily API Key for web search (Get from https://tavily.com/)
TAVILY_API_KEY=your_tavily_api_key_here
"""

def create_env_template():
    """Create .env template file if it doesn't exist"""
    if not os.path.exists('.env'):
        with open('.env', 'w') as f:
            f.write(ENV_TEMPLATE.strip())
        print("Created .env template file. Please add your API keys.")

if __name__ == "__main__":
    # Check configuration when run directly
    create_env_template()
    missing = Config.validate_config()
    
    if missing:
        print("Missing configuration:")
        for item in missing:
            print(f"  - {item}")
        print("\nPlease update your .env file with the required API keys.")
    else:
        print("Configuration validated successfully!")
        print(f"Vector DB Path: {Config.VECTOR_DB_PATH}")
        print(f"Upload Folder: {Config.UPLOAD_FOLDER}")
        print(f"Cohere Model: {Config.COHERE_MODEL}")
        print(f"Embedding Model: {Config.EMBEDDING_MODEL}")
        print(f"Similarity Threshold: {Config.SIMILARITY_THRESHOLD}")
        print(f"Confidence Thresholds: {Config.CONFIDENCE_THRESHOLDS}")