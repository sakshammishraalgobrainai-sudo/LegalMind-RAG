"""
Document Processing Module for AI Legal Assistant
Handles document upload, text extraction, chunking, and embedding generation using LangChain and Cohere
"""

import os
import uuid
import hashlib
from typing import List, Dict, Any, Optional
from pathlib import Path

# LangChain imports
from langchain.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_cohere import CohereEmbeddings
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_community.vectorstores import FAISS

from config import Config

class DocumentProcessor:
    """Handles document processing pipeline using LangChain"""
    
    def __init__(self):
        """Initialize document processor with Cohere embeddings"""
        self.embeddings = CohereEmbeddings(
            model=Config.EMBEDDING_MODEL,
            cohere_api_key=Config.COHERE_API_KEY
        )
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        # Track processed documents
        self.processed_docs: Dict[str, Dict] = {}
    
    def validate_file(self, file_path: str) -> Dict[str, Any]:
        """Validate uploaded file with detailed error reporting"""
        try:
            # Check file existence
            if not os.path.exists(file_path):
                return {'valid': False, 'error': f'File does not exist: {file_path}'}
            
            # Check if it's actually a file
            if not os.path.isfile(file_path):
                return {'valid': False, 'error': f'Path is not a file: {file_path}'}
            
            # Check file extension
            file_ext = Path(file_path).suffix.lower()
            if file_ext not in Config.SUPPORTED_FORMATS:
                return {'valid': False, 'error': f'Unsupported format: {file_ext}. Supported: {Config.SUPPORTED_FORMATS}'}
            
            # Check file size
            file_size = os.path.getsize(file_path)
            max_size = Config.MAX_DOCUMENT_SIZE_MB * 1024 * 1024
            if file_size > max_size:
                size_mb = file_size / (1024 * 1024)
                return {'valid': False, 'error': f'File too large: {size_mb:.1f}MB > {Config.MAX_DOCUMENT_SIZE_MB}MB'}
            
            # Check if file is readable
            try:
                with open(file_path, 'rb') as f:
                    f.read(1024)  # Try to read first 1KB
            except Exception as e:
                return {'valid': False, 'error': f'File not readable: {str(e)}'}
            
            return {'valid': True, 'file_size': file_size, 'file_ext': file_ext}
            
        except Exception as e:
            return {'valid': False, 'error': f'Validation error: {str(e)}'}
    
    def load_document(self, file_path: str) -> Dict[str, Any]:
        """Load document using appropriate LangChain loader with error handling"""
        result = {'success': False, 'documents': [], 'error': ''}
        
        try:
            file_ext = Path(file_path).suffix.lower()
            
            # Choose appropriate loader based on file type
            if file_ext == '.pdf':
                loader = PyPDFLoader(file_path)
            elif file_ext == '.docx':
                loader = Docx2txtLoader(file_path)
            elif file_ext == '.txt':
                loader = TextLoader(file_path, encoding='utf-8')
            else:
                result['error'] = f"Unsupported file format: {file_ext}"
                return result
            
            print(f"Loading {file_ext} document: {file_path}")
            
            # Load document
            documents = loader.load()
            
            if not documents:
                result['error'] = "No content extracted from document"
                return result
            
            # Add metadata
            for doc in documents:
                if not doc.page_content.strip():
                    continue  # Skip empty documents
                    
                doc.metadata.update({
                    'source_file': Path(file_path).name,
                    'file_type': file_ext,
                    'file_path': file_path,
                    'processed_at': str(uuid.uuid4())
                })
            
            # Filter out empty documents
            valid_documents = [doc for doc in documents if doc.page_content.strip()]
            
            if not valid_documents:
                result['error'] = "Document contains no readable text content"
                return result
            
            result.update({
                'success': True,
                'documents': valid_documents,
                'pages_loaded': len(valid_documents)
            })
            
            print(f"Successfully loaded {len(valid_documents)} pages from document")
            return result
            
        except Exception as e:
            error_msg = f"Document loading error: {str(e)}"
            print(error_msg)
            result['error'] = error_msg
            return result
    
    def chunk_documents(self, documents: List[Document]) -> Dict[str, Any]:
        """Split documents into chunks using LangChain text splitter with error handling"""
        result = {'success': False, 'chunks': [], 'error': ''}
        
        try:
            if not documents:
                result['error'] = "No documents provided for chunking"
                return result
            
            print(f"Chunking {len(documents)} documents...")
            
            chunks = self.text_splitter.split_documents(documents)
            
            if not chunks:
                result['error'] = "No chunks generated from documents"
                return result
            
            # Add chunk-specific metadata
            for i, chunk in enumerate(chunks):
                if not chunk.page_content.strip():
                    continue  # Skip empty chunks
                    
                chunk.metadata.update({
                    'chunk_id': i,
                    'chunk_size': len(chunk.page_content),
                    'total_chunks': len(chunks)
                })
            
            # Filter out empty chunks
            valid_chunks = [chunk for chunk in chunks if chunk.page_content.strip()]
            
            if not valid_chunks:
                result['error'] = "All chunks are empty after processing"
                return result
            
            result.update({
                'success': True,
                'chunks': valid_chunks,
                'chunks_count': len(valid_chunks)
            })
            
            print(f"Successfully created {len(valid_chunks)} chunks")
            return result
            
        except Exception as e:
            error_msg = f"Document chunking error: {str(e)}"
            print(error_msg)
            result['error'] = error_msg
            return result
    
    def generate_document_hash(self, file_path: str) -> str:
        """Generate hash for document to avoid duplicate processing"""
        try:
            with open(file_path, 'rb') as f:
                content = f.read()
                return hashlib.md5(content).hexdigest()
        except Exception as e:
            print(f"Hash generation error: {e}")
            return str(uuid.uuid4())
    
    def process_document(self, file_path: str, user_id: str = "default") -> Dict[str, Any]:
        """Complete document processing pipeline with detailed error reporting"""
        result = {
            'success': False,
            'message': '',
            'document_id': '',
            'chunks_count': 0,
            'file_name': '',
            'processing_time': 0,
            'error': '',
            'debug_info': {}
        }
        
        try:
            import time
            start_time = time.time()
            
            result['debug_info']['step'] = 'validation'
            print(f"Starting document processing: {file_path}")
            
            # Validate file with detailed error reporting
            validation = self.validate_file(file_path)
            if not validation['valid']:
                result['error'] = validation['error']
                result['message'] = f'File validation failed: {validation["error"]}'
                return result
            
            result['debug_info']['file_size'] = validation['file_size']
            result['debug_info']['file_ext'] = validation['file_ext']
            
            # Generate document hash and ID
            result['debug_info']['step'] = 'hashing'
            doc_hash = self.generate_document_hash(file_path)
            document_id = f"{user_id}_{doc_hash}"
            
            # Check if already processed
            if document_id in self.processed_docs:
                result.update({
                    'success': True,
                    'message': 'Document already processed',
                    'document_id': document_id,
                    'chunks_count': self.processed_docs[document_id]['chunks_count'],
                    'file_name': Path(file_path).name
                })
                return result
            
            # Load document
            result['debug_info']['step'] = 'loading'
            load_result = self.load_document(file_path)
            if not load_result['success']:
                result['error'] = load_result['error']
                result['message'] = f'Document loading failed: {load_result["error"]}'
                return result
            
            documents = load_result['documents']
            result['debug_info']['pages_loaded'] = len(documents)
            
            # Chunk documents
            result['debug_info']['step'] = 'chunking'
            chunk_result = self.chunk_documents(documents)
            if not chunk_result['success']:
                result['error'] = chunk_result['error']
                result['message'] = f'Document chunking failed: {chunk_result["error"]}'
                return result
            
            chunks = chunk_result['chunks']
            result['debug_info']['chunks_created'] = len(chunks)
            
            # Store document info
            result['debug_info']['step'] = 'storing'
            self.processed_docs[document_id] = {
                'file_name': Path(file_path).name,
                'file_path': file_path,
                'chunks_count': len(chunks),
                'chunks': chunks,
                'processed_at': time.time(),
                'user_id': user_id
            }
            
            processing_time = time.time() - start_time
            
            result.update({
                'success': True,
                'message': 'Document processed successfully',
                'document_id': document_id,
                'chunks_count': len(chunks),
                'file_name': Path(file_path).name,
                'processing_time': round(processing_time, 2)
            })
            
            print(f"Document processed successfully: {Path(file_path).name} -> {len(chunks)} chunks in {processing_time:.2f}s")
            return result
            
        except Exception as e:
            error_msg = f'Processing error: {str(e)}'
            result['error'] = error_msg
            result['message'] = error_msg
            print(f"Document processing error: {e}")
            import traceback
            result['debug_info']['traceback'] = traceback.format_exc()
            return result
    
    def get_processed_documents(self, user_id: str = "default") -> List[Dict]:
        """Get list of processed documents for a user"""
        user_docs = []
        try:
            for doc_id, doc_info in self.processed_docs.items():
                if doc_info['user_id'] == user_id:
                    user_docs.append({
                        'document_id': doc_id,
                        'file_name': doc_info['file_name'],
                        'chunks_count': doc_info['chunks_count'],
                        'processed_at': doc_info['processed_at']
                    })
        except Exception as e:
            print(f"Error getting processed documents: {e}")
        
        return user_docs
    
    def get_document_chunks(self, document_id: str) -> List[Document]:
        """Get chunks for a specific document"""
        if document_id in self.processed_docs:
            return self.processed_docs[document_id]['chunks']
        return []
    
    def remove_document(self, document_id: str) -> bool:
        """Remove a processed document"""
        try:
            if document_id in self.processed_docs:
                del self.processed_docs[document_id]
                print(f"Document removed: {document_id}")
                return True
            return False
        except Exception as e:
            print(f"Error removing document: {e}")
            return False
    
    def get_embeddings_model(self):
        """Get the embeddings model for vector store operations"""
        return self.embeddings

# Test function
def test_document_processor():
    """Test function for document processor"""
    processor = DocumentProcessor()
    
    # Test with a sample text file
    test_content = """
    This is a sample legal document for testing purposes.
    
    Section 1: Introduction
    This document outlines the terms and conditions for the legal assistant system.
    
    Section 2: Requirements
    The system must process legal documents efficiently and accurately.
    Users should be able to query the system using natural language.
    
    Section 3: Conclusion
    The system aims to provide reliable legal assistance through AI technology.
    """
    
    # Create test file
    test_file = os.path.join(Config.UPLOAD_FOLDER, 'test_document.txt')
    os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
    
    with open(test_file, 'w') as f:
        f.write(test_content)
    
    # Process document
    result = processor.process_document(test_file)
    print("Test Result:", result)
    
    # Get processed documents
    docs = processor.get_processed_documents()
    print("Processed Documents:", docs)
    
    # Clean up
    if os.path.exists(test_file):
        os.remove(test_file)

if __name__ == "__main__":
    test_document_processor()