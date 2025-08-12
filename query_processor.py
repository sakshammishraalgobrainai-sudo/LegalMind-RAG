"""
Query Processing Module for AI Legal Assistant
Handles complete RAG pipeline with intelligent fallback to web search and direct LLM using LangChain and Cohere
FIXED: INTELLIGENT FALLBACK LOGIC WITH STRICT DOCUMENT RELEVANCE DETECTION
"""

import time
from typing import Dict, Any, List, Optional
from datetime import datetime

# LangChain imports
from langchain_cohere import ChatCohere
from langchain.schema import HumanMessage, SystemMessage
from langchain.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate

# Tavily for web search
from tavily import TavilyClient

from config import Config
from vector_store_manager import VectorStoreManager

class QueryProcessor:
    """Handles query processing with intelligent RAG pipeline and fallbacks"""
    
    def __init__(self, vector_store_manager: VectorStoreManager):
        """Initialize query processor with LangChain components"""
        
        # Initialize Cohere LLM using LangChain
        self.llm = ChatCohere(
            model=Config.COHERE_MODEL,
            max_tokens=Config.MAX_TOKENS,
            temperature=Config.TEMPERATURE,
            cohere_api_key=Config.COHERE_API_KEY
        )
        
        # Vector store manager
        self.vector_manager = vector_store_manager
        
        # Web search client
        try:
            self.web_search_client = TavilyClient(api_key=Config.TAVILY_API_KEY)
            print("✅ Tavily client initialized successfully")
        except Exception as e:
            print(f"⚠️ Warning: Tavily client initialization failed: {e}")
            self.web_search_client = None
        
        # Create prompt templates
        self._create_prompt_templates()
    
    def _create_prompt_templates(self):
        """Create LangChain prompt templates for different scenarios"""
        
        # RAG prompt template (when context is available)
        self.rag_system_prompt = """You are an AI legal assistant specialized in analyzing legal documents and providing accurate legal information.

INSTRUCTIONS:
1. Answer the user's question based PRIMARILY on the provided context from legal documents
2. Be precise, accurate, and cite specific sections when possible
3. If the context doesn't fully answer the question, acknowledge the limitation
4. Provide legal disclaimers when appropriate
5. Use professional legal language but keep explanations clear

IMPORTANT:
- Only use information from the provided context
- Do not make assumptions beyond what's stated in the documents
- If unsure, clearly state the uncertainty
- Always mention that this is AI assistance and not legal advice

Context from legal documents:
{context}

Sources: {sources}"""

        # Web search prompt template (fallback)
        self.web_system_prompt = """You are an AI legal assistant that provides information based on web search results.

INSTRUCTIONS:
1. Answer based on the web search results provided
2. Synthesize information from multiple sources when available
3. Provide clear, accurate legal information
4. Include appropriate legal disclaimers
5. Mention the sources of information

IMPORTANT:
- This information is based on web search results
- Always recommend consulting with a qualified attorney
- Clearly state if information might be jurisdiction-specific

Web search results:
{web_results}"""

        # Direct LLM prompt template (final fallback)
        self.direct_system_prompt = """You are an AI legal assistant providing general legal information.

INSTRUCTIONS:
1. Provide helpful, general legal information based on your training
2. Be clear about limitations and uncertainties
3. Always recommend consulting with qualified legal professionals
4. Provide disclaimers about jurisdiction-specific laws
5. Give educational information rather than specific legal advice

IMPORTANT:
- This is general information only, not specific legal advice
- Laws vary by jurisdiction
- Always recommend consulting with qualified attorneys"""

        # Create LangChain prompt templates
        self.rag_prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(self.rag_system_prompt),
            HumanMessagePromptTemplate.from_template("{query}")
        ])
        
        self.web_prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(self.web_system_prompt),
            HumanMessagePromptTemplate.from_template("{query}")
        ])
        
        self.direct_prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(self.direct_system_prompt),
            HumanMessagePromptTemplate.from_template("{query}")
        ])
    
    def _search_documents(self, query: str, user_id: str) -> Dict[str, Any]:
        """Search in user's documents using intelligent relevance detection"""
        try:
            print(f"\n🔍 INTELLIGENT DOCUMENT SEARCH STARTED")
            print(f"User ID: {user_id}")
            print(f"Query: '{query}'")
            
            # Check if user has any documents
            store_info = self.vector_manager.get_store_info(user_id)
            if not store_info.get('exists', False):
                print(f"❌ No vector store exists for user: {user_id}")
                return {
                    'success': False,
                    'message': 'No documents uploaded yet',
                    'reason': 'no_documents',
                    'should_fallback': True
                }
            
            print(f"📊 Store info: {store_info.get('total_vectors', 0)} vectors, {store_info.get('documents_count', 0)} documents")
            
            # Get relevant context with intelligent detection
            context_result = self.vector_manager.get_relevant_context(query, user_id)
            
            print(f"📋 Document search result:")
            print(f"  - Found relevant: {context_result['found_relevant']}")
            print(f"  - Confidence: {context_result['confidence']}")
            print(f"  - Sources: {len(context_result.get('sources', []))}")
            print(f"  - Reason: {context_result.get('reason', 'N/A')}")
            if context_result.get('best_score'):
                print(f"  - Best score: {context_result['best_score']}")
            
            if context_result['found_relevant']:
                print(f"✅ DOCUMENT SEARCH SUCCESSFUL - Using document context")
                return {
                    'success': True,
                    'context': context_result['context'],
                    'sources': context_result['sources'],
                    'confidence': context_result['confidence'],
                    'method': 'document_search',
                    'best_score': context_result.get('best_score'),
                    'total_chunks': context_result.get('total_chunks', 0),
                    'should_fallback': False
                }
            else:
                fallback_reason = context_result.get('reason', 'no_relevant_content')
                print(f"DOCUMENT SEARCH FAILED - {fallback_reason}")
                print(f"WILL PROCEED TO FALLBACK")
                return {
                    'success': False,
                    'message': f'No relevant context found: {fallback_reason}',
                    'reason': fallback_reason,
                    'should_fallback': True
                }
                
        except Exception as e:
            print(f"💥 DOCUMENT SEARCH ERROR: {e}")
            return {
                'success': False,
                'message': f'Document search failed: {str(e)}',
                'reason': 'search_error',
                'should_fallback': True
            }
    
    def _is_legal_query(self, query: str) -> bool:
        """Determine if a query is legal-related to decide web search strategy"""
        query_lower = query.lower()
        
        # Non-legal keywords that should skip web search
        non_legal_keywords = [
            'weather', 'cook', 'recipe', 'pasta', 'food', 'eat', 'restaurant',
            'physics', 'chemistry', 'biology', 'science', 'quantum', 'theory',
            'machine learning', 'ai', 'programming', 'code', 'software', 'technology',
            'music', 'art', 'movie', 'entertainment', 'sports', 'game',
            'travel', 'vacation', 'hotel', 'flight', 'tourism',
            'health', 'medicine', 'doctor', 'symptom', 'treatment',
            'fashion', 'clothing', 'style', 'beauty', 'makeup'
        ]
        
        # Check for non-legal keywords
        for keyword in non_legal_keywords:
            if keyword in query_lower:
                return False
        
        # Legal keywords that strongly suggest legal content
        legal_keywords = [
            'law', 'legal', 'attorney', 'lawyer', 'court', 'judge', 'case',
            'contract', 'agreement', 'liability', 'lawsuit', 'sue', 'rights',
            'obligation', 'breach', 'damages', 'penalty', 'statute', 'regulation',
            'employment', 'termination', 'discrimination', 'harassment',
            'copyright', 'trademark', 'patent', 'intellectual property',
            'bankruptcy', 'divorce', 'custody', 'alimony', 'estate', 'will',
            'criminal', 'felony', 'misdemeanor', 'arrest', 'conviction',
            'constitutional', 'amendment', 'legislation', 'compliance'
        ]
        
        # Check for legal keywords
        for keyword in legal_keywords:
            if keyword in query_lower:
                return True
        
        # If no specific indicators, assume it might be legal (default to safe behavior)
        return True
    
    def _search_web(self, query: str) -> Dict[str, Any]:
        """Search web using Tavily API with enhanced logging and non-legal detection"""
        try:
            print(f"\n🌐 WEB SEARCH FALLBACK STARTED")
            print(f"Query: '{query}'")
            
            if not self.web_search_client:
                print(f"❌ WEB SEARCH UNAVAILABLE - No Tavily client")
                return {
                    'success': False,
                    'message': 'Web search not available - missing Tavily API key',
                    'reason': 'no_client',
                    'should_fallback': True
                }
            
            # Check if query is legal-related
            is_legal = self._is_legal_query(query)
            print(f"🔍 Query is legal-related: {is_legal}")
            
            if not is_legal:
                print(f"❌ WEB SEARCH SKIPPED - Non-legal query detected")
                print(f"🔄 Will proceed to LLM fallback")
                return {
                    'success': False,
                    'message': 'Non-legal query - skipping web search',
                    'reason': 'non_legal_query',
                    'should_fallback': True
                }
            
            # Perform web search with legal context for legal queries
            search_query = f"legal {query}" if 'legal' not in query.lower() else query
            print(f"🔍 Searching web with query: '{search_query}'")
            
            search_results = self.web_search_client.search(
                query=search_query,
                search_depth="basic",
                max_results=Config.WEB_SEARCH_MAX_RESULTS,
                include_answer=True
            )
            
            if not search_results.get('results'):
                print(f"❌ WEB SEARCH FAILED - No results found")
                return {
                    'success': False,
                    'message': 'No web search results found',
                    'reason': 'no_results',
                    'should_fallback': True
                }
            
            print(f"📊 Found {len(search_results['results'])} web results")
            
            # Process search results
            web_context = []
            sources = []
            
            for i, result in enumerate(search_results['results']):
                title = result.get('title', 'Unknown')
                content = result.get('content', '')
                url = result.get('url', '')
                score = result.get('score', 0)
                
                web_context.append(f"Source {i+1}: {title}\n{content}")
                sources.append({
                    'title': title,
                    'url': url,
                    'score': score,
                    'source_type': 'web'
                })
                
                print(f"  - {title} (score: {score})")
            
            print(f"✅ WEB SEARCH SUCCESSFUL - Using web context")
            return {
                'success': True,
                'context': '\n\n---\n\n'.join(web_context),
                'sources': sources,
                'confidence': 'medium',  # Web search always medium confidence
                'method': 'web_search',
                'total_results': len(sources),
                'should_fallback': False
            }
            
        except Exception as e:
            print(f"💥 WEB SEARCH ERROR: {e}")
            return {
                'success': False,
                'message': f'Web search failed: {str(e)}',
                'reason': 'search_error',
                'should_fallback': True
            }
    
    def _generate_response_with_context(self, query: str, context: str, sources: List[Dict], method: str) -> str:
        """Generate response using LangChain with context"""
        try:
            print(f"\n🤖 GENERATING RESPONSE WITH CONTEXT")
            print(f"Method: {method}")
            print(f"Context length: {len(context)} characters")
            print(f"Sources: {len(sources)}")
            
            if method == 'document_search':
                # Format sources for document context
                source_text = ", ".join([
                    f"{s.get('file_name', 'Unknown')} (chunk {s.get('chunk_id', 0)})" 
                    for s in sources
                ])
                
                # Use RAG prompt
                messages = self.rag_prompt.format_messages(
                    context=context,
                    sources=source_text,
                    query=query
                )
                
            elif method == 'web_search':
                # Use web search prompt
                messages = self.web_prompt.format_messages(
                    web_results=context,
                    query=query
                )
            
            # Generate response using LangChain
            print(f"📝 Calling Cohere LLM...")
            response = self.llm(messages)
            
            print(f"✅ RESPONSE GENERATED - Length: {len(response.content)} characters")
            return response.content
            
        except Exception as e:
            print(f" RESPONSE GENERATION ERROR: {e}")
            return f"I apologize, but I encountered an error while processing your query: {str(e)}"
    
    def _generate_direct_response(self, query: str) -> str:
        """Generate direct response using LLM without context"""
        try:
            print(f"\n🧠 GENERATING DIRECT LLM RESPONSE")
            print(f"Query: '{query}'")
            
            messages = self.direct_prompt.format_messages(query=query)
            
            print(f" Calling Cohere LLM for direct response...")
            response = self.llm(messages)
            
            print(f" DIRECT RESPONSE GENERATED - Length: {len(response.content)} characters")
            return response.content
            
        except Exception as e:
            print(f" DIRECT RESPONSE ERROR: {e}")
            return "I apologize, but I'm unable to process your query at the moment. Please try again later."
    
    def process_query(self, query: str, user_id: str = "default") -> Dict[str, Any]:
        """Main query processing function with intelligent fallback pipeline"""
        
        start_time = time.time()
        
        result = {
            'query': query,
            'answer': '',
            'sources': [],
            'confidence': 'low',
            'origin': Config.RESPONSE_ORIGINS['llm'],
            'processing_time': 0,
            'timestamp': datetime.now().isoformat(),
            'user_id': user_id,
            'debug_info': {},
            'fallback_reason': None
        }
        
        try:
            print(f"\n" + "="*80)
            print(f"PROCESSING QUERY: '{query[:50]}{'...' if len(query) > 50 else ''}'")
            print(f"User: {user_id}")
            print(f"Strict thresholds: similarity <= {Config.SIMILARITY_THRESHOLD}, relevance >= {Config.RELEVANCE_SCORE_THRESHOLD}")
            print(f"="*80)
            
            # Step 1: Intelligent document search with strict relevance detection
            print(f"\n📋 STEP 1: INTELLIGENT DOCUMENT SEARCH")
            doc_search_result = self._search_documents(query, user_id)
            
            result['debug_info']['doc_search'] = {
                'attempted': True,
                'success': doc_search_result['success'],
                'reason': doc_search_result.get('reason', 'unknown'),
                'should_fallback': doc_search_result.get('should_fallback', True)
            }
            
            if doc_search_result['success'] and not doc_search_result.get('should_fallback', True):
                # Document search successful with truly relevant content
                print(f"USING DOCUMENT CONTEXT")
                
                response = self._generate_response_with_context(
                    query, 
                    doc_search_result['context'], 
                    doc_search_result['sources'],
                    'document_search'
                )
                
                result.update({
                    'answer': response,
                    'sources': doc_search_result['sources'],
                    'confidence': doc_search_result['confidence'],
                    'origin': Config.RESPONSE_ORIGINS['document'],
                    'debug_info': {
                        **result['debug_info'],
                        'best_score': doc_search_result.get('best_score'),
                        'total_chunks': doc_search_result.get('total_chunks', 0)
                    }
                })
                
            else:
                # Step 2: Document search failed or content not relevant enough - try web search
                fallback_reason = doc_search_result.get('reason', 'unknown')
                result['fallback_reason'] = fallback_reason
                
                print(f"\n STEP 2: WEB SEARCH FALLBACK")
                print(f" Document search result: {fallback_reason}")
                print(f" Falling back to web search...")
                
                web_search_result = self._search_web(query)
                result['debug_info']['web_search'] = {
                    'attempted': True,
                    'success': web_search_result['success'],
                    'reason': web_search_result.get('reason', 'unknown'),
                    'should_fallback': web_search_result.get('should_fallback', True)
                }
                
                if web_search_result['success'] and not web_search_result.get('should_fallback', True):
                    # Web search successful
                    print(f" USING WEB SEARCH CONTEXT")
                    
                    response = self._generate_response_with_context(
                        query,
                        web_search_result['context'],
                        web_search_result['sources'],
                        'web_search'
                    )
                    
                    result.update({
                        'answer': response,
                        'sources': web_search_result['sources'],
                        'confidence': web_search_result['confidence'],
                        'origin': Config.RESPONSE_ORIGINS['web'],
                        'debug_info': {
                            **result['debug_info'],
                            'total_results': web_search_result.get('total_results', 0)
                        }
                    })
                    
                else:
                    # Step 3: Both document and web search failed - use direct LLM
                    print(f"\n STEP 3: DIRECT LLM FALLBACK")
                    print(f" Web search result: {web_search_result.get('reason', 'unknown')}")
                    print(f" Falling back to direct LLM knowledge...")
                    
                    response = self._generate_direct_response(query)
                    
                    result.update({
                        'answer': response,
                        'sources': [],
                        'confidence': 'low',
                        'origin': Config.RESPONSE_ORIGINS['llm']
                    })
                    
                    print(f" USING DIRECT LLM RESPONSE")
            
            # Calculate processing time
            processing_time = time.time() - start_time
            result['processing_time'] = round(processing_time, 2)
            
            print(f"\n" + "="*80)
            print(f"QUERY PROCESSING COMPLETED")
            print(f"⏱ Time: {result['processing_time']}s")
            print(f" Origin: {result['origin']}")
            print(f" Confidence: {result['confidence']}")
            print(f" Sources: {len(result['sources'])}")
            if result['fallback_reason']:
                print(f"🔄 Fallback reason: {result['fallback_reason']}")
            print(f"="*80)
            
            return result
            
        except Exception as e:
            print(f"CRITICAL ERROR in query processing: {e}")
            import traceback
            traceback.print_exc()
            
            result.update({
                'answer': f"I apologize, but I encountered a critical error while processing your query: {str(e)}",
                'processing_time': round(time.time() - start_time, 2),
                'debug_info': {
                    **result.get('debug_info', {}),
                    'error': str(e),
                    'error_type': type(e).__name__
                }
            })
            return result
    
    def validate_query(self, query: str) -> Dict[str, Any]:
        """Validate user query before processing"""
        validation = {
            'valid': True,
            'message': '',
            'suggestions': []
        }
        
        try:
            # Check query length
            if len(query.strip()) < 3:
                validation.update({
                    'valid': False,
                    'message': 'Query too short. Please provide at least 3 characters.',
                    'suggestions': ['Try asking a more specific question', 'Include relevant legal terms']
                })
                return validation
            
            if len(query) > 1000:
                validation.update({
                    'valid': False,
                    'message': 'Query too long. Please keep it under 1000 characters.',
                    'suggestions': ['Break down your question into smaller parts', 'Focus on the main legal issue']
                })
                return validation
            
            # Check for potential harmful content (basic)
            harmful_patterns = ['hack', 'illegal advice', 'how to break']
            for pattern in harmful_patterns:
                if pattern.lower() in query.lower():
                    validation.update({
                        'valid': False,
                        'message': 'Cannot process queries requesting illegal advice or harmful information.',
                        'suggestions': ['Ask for general legal information', 'Consult with a qualified attorney']
                    })
                    return validation
            
            return validation
            
        except Exception as e:
            print(f"Query validation error: {e}")
            validation.update({
                'valid': False,
                'message': 'Error validating query. Please try again.'
            })
            return validation

# Enhanced test function
def test_query_processor():
    """Test the intelligent fallback logic"""
    from document_processor import DocumentProcessor
    
    print("🧪 TESTING INTELLIGENT FALLBACK LOGIC")
    
    # Initialize components
    processor = DocumentProcessor()
    vector_manager = VectorStoreManager(processor.get_embeddings_model())
    query_processor = QueryProcessor(vector_manager)
    
    # Create specific legal document content
    test_docs = [
        Document(
            page_content="A contract is a legally enforceable agreement between two or more parties. The essential elements of a valid contract include: (1) offer, (2) acceptance, (3) consideration, and (4) mutual assent. Without these elements, a contract may be deemed invalid or unenforceable.",
            metadata={'source_file': 'contract_basics.pdf', 'chunk_id': 0, 'processed_at': 'doc1', 'page': 1}
        ),
        Document(
            page_content="Consideration in contract law refers to something of value that is exchanged between the contracting parties. This can include money, goods, services, or even a promise to refrain from doing something. Consideration must be legally sufficient but need not be adequate in economic terms.",
            metadata={'source_file': 'contract_basics.pdf', 'chunk_id': 1, 'processed_at': 'doc2', 'page': 2}
        )
    ]
    
    # Add documents to vector store
    print("\n📚 CREATING TEST DOCUMENT STORE")
    creation_result = vector_manager.create_vector_store(test_docs, "test_user")
    print(f"Store creation: {creation_result['success']}")
    
    # Test scenarios to verify fallback logic
    test_scenarios = [
        {
            'query': "What are the essential elements of a valid contract?",
            'expected_origin': 'Document',
            'description': 'SHOULD USE DOCUMENTS - Direct match'
        },
        {
            'query': "What is consideration in contract law?", 
            'expected_origin': 'Document',
            'description': 'SHOULD USE DOCUMENTS - Direct match'
        },
        {
            'query': "What is the weather like today?",
            'expected_origin': 'Web Search',  # Should fallback to web
            'description': 'SHOULD FALLBACK TO WEB - Unrelated query'
        },
        {
            'query': "How to cook pasta perfectly?",
            'expected_origin': 'LLM Knowledge',  # Should fallback to LLM
            'description': 'SHOULD FALLBACK TO LLM - Non-legal query'
        }
    ]
    
    print(f"\n🧪 RUNNING FALLBACK TESTS")
    print("="*100)
    
    for i, scenario in enumerate(test_scenarios, 1):
        print(f"\n📋 TEST {i}: {scenario['description']}")
        print(f"Query: '{scenario['query']}'")
        print(f"Expected: {scenario['expected_origin']}")
        print("-" * 80)
        
        # Process query
        result = query_processor.process_query(scenario['query'], "test_user")
        
        actual_origin = result['origin']
        confidence = result['confidence']
        fallback_reason = result.get('fallback_reason')
        
        # Check if result matches expectation
        success = "✅" if scenario['expected_origin'] in actual_origin else "⚠️"
        
        print(f"{success} Result:")
        print(f"  - Origin: {actual_origin} (expected: {scenario['expected_origin']})")
        print(f"  - Confidence: {confidence}")
        print(f"  - Processing time: {result['processing_time']}s")
        print(f"  - Sources: {len(result['sources'])}")
        if fallback_reason:
            print(f"  - Fallback reason: {fallback_reason}")
        
        # Show debug info
        debug = result.get('debug_info', {})
        doc_search = debug.get('doc_search', {})
        web_search = debug.get('web_search', {})
        print(f"  - Debug: doc_attempted={doc_search.get('attempted')}, doc_success={doc_search.get('success')}, web_attempted={web_search.get('attempted')}")
    
    # Test with user that has no documents
    print(f"\n🧪 TESTING USER WITH NO DOCUMENTS")
    print("-" * 80)
    
    no_doc_result = query_processor.process_query("What is a contract?", "empty_user")
    print(f"No documents user result:")
    print(f"  - Origin: {no_doc_result['origin']}")
    print(f"  - Should fallback to web or LLM")
    
    # Clean up
    print(f"\n🧹 CLEANING UP")
    vector_manager.delete_user_store("test_user")
    print("✅ Test completed successfully!")

if __name__ == "__main__":
    test_query_processor()