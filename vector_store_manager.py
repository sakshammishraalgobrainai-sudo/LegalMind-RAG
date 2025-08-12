"""
Vector Store Manager for AI Legal Assistant
Manages FAISS vector database with CRUD operations using LangChain and Cohere embeddings
FIXED: INTELLIGENT RELEVANCE DETECTION FOR PROPER FALLBACK
"""

import os
import pickle
import json
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

# LangChain imports
from langchain.schema import Document
from langchain_community.vectorstores import FAISS
from langchain_cohere import CohereEmbeddings

from config import Config

class VectorStoreManager:
    """Manages FAISS vector store operations with intelligent relevance detection"""
    
    def __init__(self, embeddings_model: CohereEmbeddings):
        """Initialize vector store manager"""
        self.embeddings = embeddings_model
        self.vector_stores: Dict[str, FAISS] = {}  # Per-user vector stores
        self.metadata_store: Dict[str, Dict] = {}  # Store additional metadata
        self.base_path = Config.VECTOR_DB_PATH
        
        # Ensure base directory exists
        os.makedirs(self.base_path, exist_ok=True)
        
        # Load existing vector stores
        self._load_existing_stores()
    
    def _get_user_store_path(self, user_id: str) -> str:
        """Get file path for user's vector store"""
        return os.path.join(self.base_path, f"vectorstore_{user_id}")
    
    def _get_metadata_path(self, user_id: str) -> str:
        """Get metadata file path for user"""
        return os.path.join(self.base_path, f"metadata_{user_id}.json")
    
    def _load_existing_stores(self):
        """Load existing vector stores from disk"""
        try:
            for file_path in Path(self.base_path).glob("vectorstore_*"):
                if file_path.is_dir():
                    # Extract user_id from filename
                    user_id = file_path.name.replace("vectorstore_", "")
                    
                    try:
                        # Load FAISS vector store
                        vector_store = FAISS.load_local(
                            str(file_path),
                            self.embeddings,
                            allow_dangerous_deserialization=True
                        )
                        self.vector_stores[user_id] = vector_store
                        
                        # Load metadata
                        metadata_path = self._get_metadata_path(user_id)
                        if os.path.exists(metadata_path):
                            with open(metadata_path, 'r') as f:
                                self.metadata_store[user_id] = json.load(f)
                        else:
                            self.metadata_store[user_id] = {}
                        
                        print(f"Loaded vector store for user: {user_id}")
                        
                    except Exception as e:
                        print(f"Error loading vector store for {user_id}: {e}")
                        
        except Exception as e:
            print(f"Error loading existing stores: {e}")
    
    def _save_vector_store(self, user_id: str):
        """Save vector store to disk"""
        try:
            if user_id in self.vector_stores:
                store_path = self._get_user_store_path(user_id)
                self.vector_stores[user_id].save_local(store_path)
                
                # Save metadata
                metadata_path = self._get_metadata_path(user_id)
                with open(metadata_path, 'w') as f:
                    json.dump(self.metadata_store.get(user_id, {}), f, indent=2)
                
                print(f"Saved vector store for user: {user_id}")
                
        except Exception as e:
            print(f"Error saving vector store for {user_id}: {e}")
    
    def create_vector_store(self, documents: List[Document], user_id: str = "default") -> Dict[str, Any]:
        """Create new vector store from documents"""
        result = {
            'success': False,
            'message': '',
            'documents_count': 0,
            'store_size': 0
        }
        
        try:
            if not documents:
                result['message'] = 'No documents provided'
                return result
            
            # Create FAISS vector store using LangChain
            vector_store = FAISS.from_documents(documents, self.embeddings)
            
            # If user already has a store, merge with existing
            if user_id in self.vector_stores:
                # Merge with existing store
                self.vector_stores[user_id].merge_from(vector_store)
                print(f"Merged {len(documents)} documents into existing store for {user_id}")
            else:
                # Create new store
                self.vector_stores[user_id] = vector_store
                self.metadata_store[user_id] = {}
                print(f"Created new vector store for {user_id} with {len(documents)} documents")
            
            # Update metadata
            if user_id not in self.metadata_store:
                self.metadata_store[user_id] = {}
            
            # Add document metadata
            for doc in documents:
                doc_id = doc.metadata.get('processed_at', 'unknown')
                self.metadata_store[user_id][doc_id] = {
                    'source_file': doc.metadata.get('source_file', ''),
                    'chunk_count': 1,
                    'added_at': doc.metadata.get('processed_at', ''),
                    'file_type': doc.metadata.get('file_type', '')
                }
            
            # Save to disk
            self._save_vector_store(user_id)
            
            # Get store statistics
            store_size = self.vector_stores[user_id].index.ntotal if hasattr(self.vector_stores[user_id], 'index') else len(documents)
            
            result.update({
                'success': True,
                'message': 'Vector store created successfully',
                'documents_count': len(documents),
                'store_size': store_size
            })
            
            return result
            
        except Exception as e:
            result['message'] = f'Vector store creation error: {str(e)}'
            print(f"Error creating vector store: {e}")
            return result
    
    def add_documents(self, documents: List[Document], user_id: str = "default") -> Dict[str, Any]:
        """Add documents to existing vector store"""
        result = {
            'success': False,
            'message': '',
            'added_count': 0
        }
        
        try:
            if not documents:
                result['message'] = 'No documents provided'
                return result
            
            # If no store exists, create one
            if user_id not in self.vector_stores:
                return self.create_vector_store(documents, user_id)
            
            # Add documents to existing store
            self.vector_stores[user_id].add_documents(documents)
            
            # Update metadata
            for doc in documents:
                doc_id = doc.metadata.get('processed_at', 'unknown')
                self.metadata_store[user_id][doc_id] = {
                    'source_file': doc.metadata.get('source_file', ''),
                    'chunk_count': 1,
                    'added_at': doc.metadata.get('processed_at', ''),
                    'file_type': doc.metadata.get('file_type', '')
                }
            
            # Save to disk
            self._save_vector_store(user_id)
            
            result.update({
                'success': True,
                'message': 'Documents added successfully',
                'added_count': len(documents)
            })
            
            print(f"Added {len(documents)} documents to vector store for {user_id}")
            return result
            
        except Exception as e:
            result['message'] = f'Error adding documents: {str(e)}'
            print(f"Error adding documents: {e}")
            return result
    
    def _check_keyword_relevance(self, query: str, content: str) -> float:
        """Check if content is relevant using keyword matching"""
        query_lower = query.lower()
        content_lower = content.lower()
        
        # Count relevant legal keywords
        keyword_matches = 0
        total_keywords_in_query = 0
        
        for keyword in Config.LEGAL_KEYWORDS:
            if keyword in query_lower:
                total_keywords_in_query += 1
                if keyword in content_lower:
                    keyword_matches += 1
        
        # Calculate keyword relevance score
        if total_keywords_in_query == 0:
            return 0.5  # Neutral score if no legal keywords in query
        
        keyword_score = keyword_matches / total_keywords_in_query
        return keyword_score
    
    def _is_content_truly_relevant(self, query: str, doc: Document, similarity_score: float) -> bool:
        """Determine if content is truly relevant using multiple criteria"""
        
        # Criterion 1: Similarity score must be good enough
        if similarity_score > Config.SIMILARITY_THRESHOLD:
            return False
        
        # Criterion 2: Check keyword relevance
        keyword_relevance = self._check_keyword_relevance(query, doc.page_content)
        
        # Criterion 3: Content length check (too short chunks might not be meaningful)
        content_length = len(doc.page_content.strip())
        if content_length < 50:  # Very short content
            return False
        
        # Criterion 4: Check if content contains query-related terms
        query_words = set(query.lower().split())
        content_words = set(doc.page_content.lower().split())
        common_words = query_words.intersection(content_words)
        word_overlap = len(common_words) / max(len(query_words), 1)
        
        # Combine criteria for final decision
        relevance_score = (
            (1 - similarity_score / Config.SIMILARITY_THRESHOLD) * 0.4 +  # Similarity weight
            keyword_relevance * 0.3 +  # Keyword weight
            word_overlap * 0.3  # Word overlap weight
        )
        
        print(f"   Relevance analysis - Sim: {similarity_score:.3f}, Keywords: {keyword_relevance:.3f}, Overlap: {word_overlap:.3f}, Final: {relevance_score:.3f}")
        
        return relevance_score >= Config.RELEVANCE_SCORE_THRESHOLD  # Now 0.5 instead of 0.7
    
    def similarity_search(self, query: str, user_id: str = "default", k: int = None) -> List[Tuple[Document, float]]:
        """Perform similarity search with scores - STRICT FILTERING FOR PROPER FALLBACK"""
        try:
            if user_id not in self.vector_stores:
                print(f"No vector store found for user: {user_id}")
                return []
            
            k = k or Config.RETRIEVAL_K
            
            # Perform similarity search with scores
            results = self.vector_stores[user_id].similarity_search_with_score(
                query, k=k
            )
            
            print(f"\n=== STRICT SIMILARITY SEARCH ===")
            print(f"Query: {query}")
            print(f"STRICT threshold: {Config.SIMILARITY_THRESHOLD}")
            print(f"Raw results count: {len(results)}")
            print(f"All scores (L2 distances - lower is better):")
            
            for i, (doc, score) in enumerate(results):
                print(f"  {i+1}. Score: {score:.4f} | Content: {doc.page_content[:80]}...")
            
            # STRICT FILTERING: Only keep truly similar documents
            filtered_results = [
                (doc, score) for doc, score in results 
                if score <= Config.SIMILARITY_THRESHOLD  # Much stricter: 1.2 instead of 2.5
            ]
            
            print(f"Results after STRICT filtering (distance <= {Config.SIMILARITY_THRESHOLD}): {len(filtered_results)}")
            
            if filtered_results:
                best_score = min(score for _, score in filtered_results)
                print(f"Best score after filtering: {best_score:.4f}")
            else:
                print(f"❌ NO documents passed strict similarity check - will fallback to web/LLM")
            
            print(f"=== END STRICT SEARCH ===\n")
            
            return filtered_results
            
        except Exception as e:
            print(f"Similarity search error: {e}")
            return []
    
    def get_relevant_context(self, query: str, user_id: str = "default", k: int = None) -> Dict[str, Any]:
        """Get relevant context with intelligent relevance detection - FIXED FALLBACK LOGIC"""
        try:
            print(f"\n🔍 INTELLIGENT DOCUMENT SEARCH")
            print(f"Query: '{query}'")
            print(f"Similarity threshold: {Config.SIMILARITY_THRESHOLD}")
            
            # Perform similarity search
            search_results = self.similarity_search(query, user_id, k)
            
            if not search_results:
                print(f"No documents found above similarity threshold")
                return {
                    'context': '',
                    'sources': [],
                    'confidence': 'low',
                    'found_relevant': False,
                    'reason': 'no_similar_docs'
                }
            
            print(f"📊 Found {len(search_results)} documents above threshold")
            
            # Filter for truly relevant content using multiple criteria
            truly_relevant = []
            for doc, score in search_results:
                if self._is_content_truly_relevant(query, doc, score):
                    truly_relevant.append((doc, score))
                    print(f"   ✅ RELEVANT: {doc.page_content[:80]}... (score: {score:.3f})")
                else:
                    print(f"NOT RELEVANT: {doc.page_content[:80]}... (score: {score:.3f})")
            
            # Check if we have enough truly relevant content
            if len(truly_relevant) < Config.MIN_RELEVANT_CHUNKS:
                print(f"Insufficient relevant chunks: {len(truly_relevant)} < {Config.MIN_RELEVANT_CHUNKS}")
                return {
                    'context': '',
                    'sources': [],
                    'confidence': 'low',
                    'found_relevant': False,
                    'reason': 'insufficient_relevance'
                }
            
            # Extract context and metadata from truly relevant docs
            contexts = []
            sources = []
            scores = []
            
            for doc, score in truly_relevant:
                contexts.append(doc.page_content)
                sources.append({
                    'file_name': doc.metadata.get('source_file', 'Unknown'),
                    'chunk_id': doc.metadata.get('chunk_id', 0),
                    'score': round(score, 4),
                    'page': doc.metadata.get('page', None)
                })
                scores.append(score)
            
            min_score = min(scores)
            avg_score = sum(scores) / len(scores)
            
            print(f"📊 Best score: {min_score:.4f}, Avg score: {avg_score:.4f}")
            
            # Determine confidence level using STRICTER thresholds
            if min_score <= Config.CONFIDENCE_THRESHOLDS['high']:
                confidence = 'high'
            elif min_score <= Config.CONFIDENCE_THRESHOLDS['medium']:
                confidence = 'medium'
            elif min_score <= Config.CONFIDENCE_THRESHOLDS['low']:
                confidence = 'low'
            else:
                confidence = 'very_low'
            
            # Combine contexts
            combined_context = "\n\n".join(contexts)
            
            print(f"✅ USING {len(contexts)} TRULY RELEVANT chunks")
            print(f"🎯 Confidence: {confidence} (best score: {min_score:.4f})")
            
            return {
                'context': combined_context,
                'sources': sources,
                'confidence': confidence,
                'found_relevant': True,
                'total_chunks': len(contexts),
                'best_score': round(min_score, 4),
                'avg_score': round(avg_score, 4)
            }
            
        except Exception as e:
            print(f"💥 Error getting relevant context: {e}")
            return {
                'context': '',
                'sources': [],
                'confidence': 'low',
                'found_relevant': False,
                'error': str(e)
            }
    
    def delete_user_store(self, user_id: str) -> bool:
        """Delete entire vector store for a user"""
        try:
            # Remove from memory
            if user_id in self.vector_stores:
                del self.vector_stores[user_id]
            
            if user_id in self.metadata_store:
                del self.metadata_store[user_id]
            
            # Remove from disk
            store_path = self._get_user_store_path(user_id)
            metadata_path = self._get_metadata_path(user_id)
            
            if os.path.exists(store_path):
                import shutil
                shutil.rmtree(store_path)
            
            if os.path.exists(metadata_path):
                os.remove(metadata_path)
            
            print(f"Deleted vector store for user: {user_id}")
            return True
            
        except Exception as e:
            print(f"Error deleting vector store: {e}")
            return False
    
    def get_store_info(self, user_id: str = "default") -> Dict[str, Any]:
        """Get information about user's vector store"""
        try:
            if user_id not in self.vector_stores:
                return {
                    'exists': False,
                    'message': 'No vector store found for user'
                }
            
            store = self.vector_stores[user_id]
            metadata = self.metadata_store.get(user_id, {})
            
            # Get store statistics
            total_vectors = store.index.ntotal if hasattr(store, 'index') else 0
            documents_count = len(metadata)
            
            return {
                'exists': True,
                'total_vectors': total_vectors,
                'documents_count': documents_count,
                'metadata': metadata,
                'user_id': user_id
            }
            
        except Exception as e:
            print(f"Error getting store info: {e}")
            return {
                'exists': False,
                'error': str(e)
            }

# Test function with better debugging
def test_vector_store():
    """Test function for vector store manager with strict fallback testing"""
    from document_processor import DocumentProcessor
    
    # Initialize processor and vector store
    processor = DocumentProcessor()
    vector_manager = VectorStoreManager(processor.get_embeddings_model())
    
    # Create test documents with very specific legal content
    test_docs = [
        Document(
            page_content="A contract is a legally enforceable agreement between two or more parties. The essential elements of a valid contract include: (1) offer, (2) acceptance, (3) consideration, and (4) mutual assent. Without these elements, a contract may be deemed invalid or unenforceable.",
            metadata={'source_file': 'contract_basics.pdf', 'chunk_id': 0, 'processed_at': 'test1'}
        ),
        Document(
            page_content="In contract law, consideration refers to something of value that is exchanged between parties. This can include money, goods, services, or even a promise to refrain from doing something. Consideration must be legally sufficient but need not be adequate in economic terms.",
            metadata={'source_file': 'contract_basics.pdf', 'chunk_id': 1, 'processed_at': 'test2'}
        ),
        Document(
            page_content="Employment contracts typically include terms regarding salary, benefits, job responsibilities, termination clauses, and confidentiality agreements. At-will employment means either party can terminate the relationship at any time without cause, subject to certain legal exceptions.",
            metadata={'source_file': 'employment_law.pdf', 'chunk_id': 0, 'processed_at': 'test3'}
        )
    ]
    
    # Add documents to vector store
    print("=== CREATING TEST DOCUMENT STORE ===")
    creation_result = vector_manager.create_vector_store(test_docs, "test_user")
    print(f"Store creation: {creation_result['success']}")
    
    # Test queries with different expected outcomes
    test_scenarios = [
        {
            'query': "What are the essential elements of a valid contract?",
            'expected': 'document',  # Should find in documents
            'description': 'SHOULD USE DOCUMENTS - Direct contract question'
        },
        {
            'query': "What is consideration in contract law?", 
            'expected': 'document',  # Should find in documents
            'description': 'SHOULD USE DOCUMENTS - Direct consideration question'
        },
        {
            'query': "What is the weather like today?",
            'expected': 'fallback',  # Should NOT find in documents
            'description': 'SHOULD FALLBACK - Completely unrelated question'
        },
        {
            'query': "How to cook pasta?",
            'expected': 'fallback',  # Should NOT find in documents
            'description': 'SHOULD FALLBACK - Non-legal question'
        },
        {
            'query': "What is quantum physics?",
            'expected': 'fallback',  # Should NOT find in documents
            'description': 'SHOULD FALLBACK - Science question'
        }
    ]
    
    print(f"\n=== TESTING STRICT FALLBACK LOGIC ===")
    print("="*100)
    
    for i, scenario in enumerate(test_scenarios, 1):
        print(f"\n📋 TEST {i}: {scenario['description']}")
        print(f"Query: '{scenario['query']}'")
        print(f"Expected: {scenario['expected']}")
        print("-" * 80)
        
        # Test relevance detection
        context = vector_manager.get_relevant_context(scenario['query'], "test_user")
        
        found_relevant = context['found_relevant']
        confidence = context['confidence']
        reason = context.get('reason', 'found_relevant')
        
        if scenario['expected'] == 'document':
            success = "Sucess" if found_relevant else "No Sucess"
            print(f"{success} Expected documents, Found relevant: {found_relevant}")
        else:  # fallback expected
            success = "Success" if not found_relevant else "No Success"
            print(f"{success} Expected fallback, Found relevant: {found_relevant}")
        
        print(f"  - Confidence: {confidence}")
        print(f"  - Reason: {reason}")
        print(f"  - Sources: {len(context.get('sources', []))}")
        
        if context.get('best_score'):
            print(f"  - Best score: {context['best_score']}")
    
    # Clean up
    print(f"\n🧹 CLEANING UP")
    vector_manager.delete_user_store("test_user")
    print("✅ Test completed successfully!")

if __name__ == "__main__":
    test_vector_store()