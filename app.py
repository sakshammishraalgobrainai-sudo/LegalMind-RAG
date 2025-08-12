"""
Flask API for AI Legal Assistant
Provides RESTful endpoints for document processing, query handling, and session management
"""

import os
import traceback
import json
import numpy as np
from datetime import datetime
from werkzeug.utils import secure_filename
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# Import our modules
from config import Config, create_env_template
from document_processor import DocumentProcessor
from vector_store_manager import VectorStoreManager
from query_processor import QueryProcessor
from session_manager import SessionManager

def convert_numpy_types(obj):
    """
    Recursively convert NumPy types to Python native types for JSON serialization
    """
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_numpy_types(item) for item in obj)
    return obj

class NumpyJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles NumPy types"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyJSONEncoder, self).default(obj)

class LegalAssistantAPI:
    """Main API class for the legal assistant"""
    
    def __init__(self):
        """Initialize the Flask application and all components"""
        
        # Create Flask app
        self.app = Flask(__name__)
        self.app.config['MAX_CONTENT_LENGTH'] = Config.MAX_DOCUMENT_SIZE_MB * 1024 * 1024
        self.app.config['UPLOAD_FOLDER'] = Config.UPLOAD_FOLDER
        
        # Set custom JSON encoder for NumPy types
        self.app.json_encoder = NumpyJSONEncoder
        
        # Enable CORS for frontend integration
        CORS(self.app)
        
        # Initialize components
        self._initialize_components()
        
        # Register routes
        self._register_routes()
        
        # Setup error handlers
        self._setup_error_handlers()
    
    def _initialize_components(self):
        """Initialize all system components"""
        try:
            print("Initializing AI Legal Assistant components...")
            
            # Check configuration
            missing_config = Config.validate_config()
            if missing_config:
                print("ERROR: Missing configuration:")
                for item in missing_config:
                    print(f"  - {item}")
                print("Please update your .env file with required API keys.")
                raise Exception("Missing required configuration")
            
            # Initialize document processor
            self.document_processor = DocumentProcessor()
            print("✓ Document processor initialized")
            
            # Initialize vector store manager
            self.vector_manager = VectorStoreManager(
                self.document_processor.get_embeddings_model()
            )
            print("✓ Vector store manager initialized")
            
            # Initialize query processor
            self.query_processor = QueryProcessor(self.vector_manager)
            print("✓ Query processor initialized")
            
            # Initialize session manager
            self.session_manager = SessionManager()
            print("✓ Session manager initialized")
            
            print("All components initialized successfully!")
            
        except Exception as e:
            print(f"ERROR initializing components: {e}")
            traceback.print_exc()
            raise
    
    def _safe_jsonify(self, data, status_code=200):
        """Safely convert data to JSON, handling NumPy types"""
        try:
            # Convert NumPy types before jsonifying
            safe_data = convert_numpy_types(data)
            return jsonify(safe_data), status_code
        except Exception as e:
            print(f"JSON serialization error: {e}")
            return jsonify({
                'success': False,
                'message': 'Error serializing response data'
            }), 500
    
    def _register_routes(self):
        """Register all API routes"""
        
        @self.app.route('/', methods=['GET'])
        def health_check():
            """Health check endpoint"""
            data = {
                'status': 'healthy',
                'message': 'AI Legal Assistant API is running',
                'version': '1.0.0',
                'timestamp': datetime.now().isoformat()
            }
            return self._safe_jsonify(data)
        
        @self.app.route('/api/upload', methods=['POST'])
        def upload_document():
            """Upload and process legal document"""
            try:
                # Get user ID from request
                user_id = request.form.get('user_id', 'default')
                
                # Check if file is present
                if 'file' not in request.files:
                    return self._safe_jsonify({
                        'success': False,
                        'message': 'No file provided'
                    }, 400)
                
                file = request.files['file']
                if file.filename == '':
                    return self._safe_jsonify({
                        'success': False,
                        'message': 'No file selected'
                    }, 400)
                
                # Secure filename and save
                filename = secure_filename(file.filename)
                if not filename:
                    return self._safe_jsonify({
                        'success': False,
                        'message': 'Invalid filename'
                    }, 400)
                
                # Check file extension
                file_ext = os.path.splitext(filename)[1].lower()
                if file_ext not in Config.SUPPORTED_FORMATS:
                    return self._safe_jsonify({
                        'success': False,
                        'message': f'Unsupported file format. Supported formats: {", ".join(Config.SUPPORTED_FORMATS)}'
                    }, 400)
                
                # Save file
                file_path = os.path.join(Config.UPLOAD_FOLDER, f"{user_id}_{filename}")
                file.save(file_path)
                
                # Process document
                process_result = self.document_processor.process_document(file_path, user_id)
                
                if not process_result['success']:
                    # Clean up file if processing failed
                    if os.path.exists(file_path):
                        os.remove(file_path)
                    return self._safe_jsonify(process_result, 500)
                
                # Get document chunks
                document_id = process_result['document_id']
                chunks = self.document_processor.get_document_chunks(document_id)
                
                # Add to vector store
                vector_result = self.vector_manager.add_documents(chunks, user_id)
                
                # Combine results
                result = {
                    'success': True,
                    'message': 'Document uploaded and processed successfully',
                    'document_id': document_id,
                    'file_name': process_result['file_name'],
                    'chunks_count': process_result['chunks_count'],
                    'processing_time': process_result['processing_time'],
                    'vector_store_updated': vector_result['success'],
                    'user_id': user_id
                }
                
                return self._safe_jsonify(result)
                
            except Exception as e:
                print(f"Upload error: {e}")
                traceback.print_exc()
                return self._safe_jsonify({
                    'success': False,
                    'message': f'Upload error: {str(e)}'
                }, 500)
        
        @self.app.route('/api/query', methods=['POST'])
        def process_query():
            """Process user query with RAG pipeline"""
            try:
                data = request.get_json()
                
                if not data or 'query' not in data:
                    return self._safe_jsonify({
                        'success': False,
                        'message': 'No query provided'
                    }, 400)
                
                query = data['query'].strip()
                user_id = data.get('user_id', 'default')
                
                # Validate query
                validation = self.query_processor.validate_query(query)
                if not validation['valid']:
                    return self._safe_jsonify({
                        'success': False,
                        'message': validation['message'],
                        'suggestions': validation['suggestions']
                    }, 400)
                
                # Get contextual information
                context_info = self.session_manager.get_contextual_query_info(user_id, query)
                
                # Process query with context if it's a follow-up
                if context_info['is_follow_up'] and context_info['contextual_prompt']:
                    # Enhance query with context for better processing
                    enhanced_query = f"{query}\n\nContext: {context_info['contextual_prompt']}"
                    result = self.query_processor.process_query(enhanced_query, user_id)
                else:
                    result = self.query_processor.process_query(query, user_id)
                
                # Convert any NumPy types in the result
                result = convert_numpy_types(result)
                
                # Add interaction to session
                interaction = self.session_manager.add_interaction(user_id, query, result)
                
                # Add session information to result
                result.update({
                    'success': True,
                    'session_id': interaction['session_id'],
                    'is_follow_up': interaction['is_follow_up'],
                    'conversation_context': context_info.get('conversation_history', [])[-2:] if context_info['is_follow_up'] else []
                })
                
                return self._safe_jsonify(result)
                
            except Exception as e:
                print(f"Query processing error: {e}")
                traceback.print_exc()
                return self._safe_jsonify({
                    'success': False,
                    'message': f'Query processing error: {str(e)}'
                }, 500)
        
        @self.app.route('/api/documents', methods=['GET'])
        def list_documents():
            """List user's uploaded documents"""
            try:
                user_id = request.args.get('user_id', 'default')
                
                # Get processed documents
                documents = self.document_processor.get_processed_documents(user_id)
                
                # Get vector store info
                store_info = self.vector_manager.get_store_info(user_id)
                
                result = {
                    'success': True,
                    'documents': documents,
                    'vector_store_info': store_info,
                    'user_id': user_id
                }
                
                return self._safe_jsonify(result)
                
            except Exception as e:
                print(f"List documents error: {e}")
                return self._safe_jsonify({
                    'success': False,
                    'message': f'Error listing documents: {str(e)}'
                }, 500)
        
        @self.app.route('/api/session', methods=['GET'])
        def get_session_info():
            """Get session information"""
            try:
                user_id = request.args.get('user_id', 'default')
                
                session_summary = self.session_manager.get_user_sessions_summary(user_id)
                
                return self._safe_jsonify({
                    'success': True,
                    'session': session_summary
                })
                
            except Exception as e:
                print(f"Session info error: {e}")
                return self._safe_jsonify({
                    'success': False,
                    'message': f'Error getting session info: {str(e)}'
                }, 500)
        
        @self.app.route('/api/session/history', methods=['GET'])
        def get_conversation_history():
            """Get conversation history"""
            try:
                user_id = request.args.get('user_id', 'default')
                limit = int(request.args.get('limit', 10))
                
                session = self.session_manager.get_session(user_id)
                if not session:
                    return self._safe_jsonify({
                        'success': False,
                        'message': 'No session found'
                    }, 404)
                
                history = session.get_recent_context(limit)
                
                return self._safe_jsonify({
                    'success': True,
                    'history': history,
                    'session_id': session.session_id,
                    'user_id': user_id
                })
                
            except Exception as e:
                print(f"History error: {e}")
                return self._safe_jsonify({
                    'success': False,
                    'message': f'Error getting history: {str(e)}'
                }, 500)
        
        @self.app.route('/api/documents/<document_id>', methods=['DELETE'])
        def delete_document():
            """Delete a specific document"""
            try:
                user_id = request.args.get('user_id', 'default')
                document_id = request.view_args['document_id']
                
                # Remove from document processor
                removed = self.document_processor.remove_document(document_id)
                
                if removed:
                    # Note: In a production system, you might want to rebuild the vector store
                    # For now, we'll just acknowledge the removal
                    return self._safe_jsonify({
                        'success': True,
                        'message': 'Document removed successfully',
                        'document_id': document_id
                    })
                else:
                    return self._safe_jsonify({
                        'success': False,
                        'message': 'Document not found'
                    }, 404)
                
            except Exception as e:
                print(f"Delete document error: {e}")
                return self._safe_jsonify({
                    'success': False,
                    'message': f'Error deleting document: {str(e)}'
                }, 500)
        
        @self.app.route('/api/upload/bulk', methods=['POST'])
        def bulk_upload_documents():
            """Upload multiple documents in a single request"""
            try:
                # Get user ID from request
                user_id = request.form.get('user_id', 'default')
                
                # Check if files are present
                if 'files' not in request.files:
                    return self._safe_jsonify({
                        'success': False,
                        'message': 'No files provided'
                    }, 400)
                
                files = request.files.getlist('files')
                
                if not files or all(f.filename == '' for f in files):
                    return self._safe_jsonify({
                        'success': False,
                        'message': 'No files selected'
                    }, 400)
                
                results = []
                successful_uploads = 0
                failed_uploads = 0
                
                for file in files:
                    if file.filename == '':
                        continue
                        
                    try:
                        # Secure filename
                        filename = secure_filename(file.filename)
                        if not filename:
                            results.append({
                                'filename': file.filename,
                                'success': False,
                                'message': 'Invalid filename'
                            })
                            failed_uploads += 1
                            continue
                        
                        # Check file extension
                        file_ext = os.path.splitext(filename)[1].lower()
                        if file_ext not in Config.SUPPORTED_FORMATS:
                            results.append({
                                'filename': filename,
                                'success': False,
                                'message': f'Unsupported file format: {file_ext}'
                            })
                            failed_uploads += 1
                            continue
                        
                        # Save file
                        file_path = os.path.join(Config.UPLOAD_FOLDER, f"{user_id}_{filename}")
                        file.save(file_path)
                        
                        # Process document
                        process_result = self.document_processor.process_document(file_path, user_id)
                        
                        if not process_result['success']:
                            # Clean up file if processing failed
                            if os.path.exists(file_path):
                                os.remove(file_path)
                            results.append({
                                'filename': filename,
                                'success': False,
                                'message': process_result.get('message', 'Processing failed')
                            })
                            failed_uploads += 1
                            continue
                        
                        # Get document chunks and add to vector store
                        document_id = process_result['document_id']
                        chunks = self.document_processor.get_document_chunks(document_id)
                        vector_result = self.vector_manager.add_documents(chunks, user_id)
                        
                        # Add successful result
                        results.append({
                            'filename': filename,
                            'success': True,
                            'document_id': document_id,
                            'chunks_count': process_result['chunks_count'],
                            'processing_time': process_result['processing_time'],
                            'vector_store_updated': vector_result['success']
                        })
                        successful_uploads += 1
                        
                    except Exception as e:
                        print(f"Error processing file {file.filename}: {e}")
                        results.append({
                            'filename': file.filename if hasattr(file, 'filename') else 'unknown',
                            'success': False,
                            'message': f'Processing error: {str(e)}'
                        })
                        failed_uploads += 1
                
                # Return summary
                summary = {
                    'success': True,
                    'message': f'Bulk upload completed. {successful_uploads} successful, {failed_uploads} failed',
                    'total_files': len([f for f in files if f.filename != '']),
                    'successful_uploads': successful_uploads,
                    'failed_uploads': failed_uploads,
                    'results': results,
                    'user_id': user_id
                }
                
                return self._safe_jsonify(summary)
                
            except Exception as e:
                print(f"Bulk upload error: {e}")
                traceback.print_exc()
                return self._safe_jsonify({
                    'success': False,
                    'message': f'Bulk upload error: {str(e)}'
                }, 500)

        @self.app.route('/api/admin/stats', methods=['GET'])
        def get_system_stats():
            """Get system statistics (admin endpoint)"""
            try:
                # Cleanup expired sessions first
                self.session_manager.cleanup_expired_sessions()
                
                sessions_summary = self.session_manager.get_all_sessions_summary()
                
                # Get basic system stats
                stats = {
                    'sessions': sessions_summary,
                    'config': {
                        'supported_formats': Config.SUPPORTED_FORMATS,
                        'max_file_size_mb': Config.MAX_DOCUMENT_SIZE_MB,
                        'chunk_size': Config.CHUNK_SIZE,
                        'retrieval_k': Config.RETRIEVAL_K,
                        'session_timeout_minutes': Config.SESSION_TIMEOUT_MINUTES
                    },
                    'timestamp': datetime.now().isoformat()
                }
                
                return self._safe_jsonify({
                    'success': True,
                    'stats': stats
                })
                
            except Exception as e:
                print(f"Stats error: {e}")
                return self._safe_jsonify({
                    'success': False,
                    'message': f'Error getting stats: {str(e)}'
                }, 500)
    
    def _setup_error_handlers(self):
        """Setup global error handlers"""
        
        @self.app.errorhandler(413)
        def file_too_large(e):
            return self._safe_jsonify({
                'success': False,
                'message': f'File too large. Maximum size: {Config.MAX_DOCUMENT_SIZE_MB}MB'
            }, 413)
        
        @self.app.errorhandler(404)
        def not_found(e):
            return self._safe_jsonify({
                'success': False,
                'message': 'Endpoint not found'
            }, 404)
        
        @self.app.errorhandler(500)
        def internal_error(e):
            return self._safe_jsonify({
                'success': False,
                'message': 'Internal server error'
            }, 500)
    
    def run(self, host=None, port=None, debug=None):
        """Run the Flask application"""
        self.app.run(
            host=host or Config.FLASK_HOST,
            port=port or Config.FLASK_PORT,
            debug=debug if debug is not None else Config.FLASK_DEBUG
        )

# Create the API instance
def create_app():
    """Factory function to create Flask app"""
    try:
        # Create environment template if needed
        create_env_template()
        
        # Create API instance
        api = LegalAssistantAPI()
        return api.app
    except Exception as e:
        print(f"Failed to create app: {e}")
        traceback.print_exc()
        raise

# Main entry point
if __name__ == '__main__':
    try:
        print("Starting AI Legal Assistant API...")
        print(f"Configuration:")
        print(f"  - Host: {Config.FLASK_HOST}")
        print(f"  - Port: {Config.FLASK_PORT}")
        print(f"  - Debug: {Config.FLASK_DEBUG}")
        print(f"  - Upload folder: {Config.UPLOAD_FOLDER}")
        print(f"  - Vector DB path: {Config.VECTOR_DB_PATH}")
        
        # Create and run the application
        api = LegalAssistantAPI()
        api.run()
        
    except KeyboardInterrupt:
        print("\nShutting down gracefully...")
    except Exception as e:
        print(f"Failed to start application: {e}")
        traceback.print_exc()