"""
Streamlit Frontend for AI Legal Assistant
Provides a user-friendly interface for document upload and querying
"""

import streamlit as st
import requests
import json
import time
from datetime import datetime
from pathlib import Path
import os

# Page configuration
st.set_page_config(
    page_title="AI Legal Assistant",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Configuration
API_BASE_URL = "http://localhost:5000"
DEFAULT_USER_ID = "streamlit_user"

class StreamlitLegalAssistant:
    """Streamlit interface for the legal assistant"""
    
    def __init__(self):
        self.api_url = API_BASE_URL
        self.user_id = self._get_user_id()
        
        # Initialize session state
        if 'chat_history' not in st.session_state:
            st.session_state.chat_history = []
        if 'uploaded_documents' not in st.session_state:
            st.session_state.uploaded_documents = []
        if 'api_status' not in st.session_state:
            st.session_state.api_status = 'unknown'
        if 'last_query' not in st.session_state:
            st.session_state.last_query = ""
    
    def _get_user_id(self):
        """Get or create user ID"""
        if 'user_id' not in st.session_state:
            st.session_state.user_id = DEFAULT_USER_ID
        return st.session_state.user_id
    
    def check_api_status(self):
        """Check if the API is running"""
        try:
            response = requests.get(f"{self.api_url}/", timeout=5)
            if response.status_code == 200:
                st.session_state.api_status = 'running'
                return True
            else:
                st.session_state.api_status = 'error'
                return False
        except requests.exceptions.RequestException:
            st.session_state.api_status = 'offline'
            return False
    
    def upload_document(self, uploaded_file):
        """Upload document to the API"""
        try:
            files = {'file': (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            data = {'user_id': self.user_id}
            
            response = requests.post(
                f"{self.api_url}/api/upload",
                files=files,
                data=data,
                timeout=30
            )
            
            return response.json()
            
        except requests.exceptions.RequestException as e:
            return {'success': False, 'message': f'Upload failed: {str(e)}'}
    
    def query_assistant(self, query):
        """Send query to the assistant"""
        try:
            data = {
                'query': query,
                'user_id': self.user_id
            }
            
            response = requests.post(
                f"{self.api_url}/api/query",
                json=data,
                timeout=60
            )
            
            return response.json()
            
        except requests.exceptions.RequestException as e:
            return {'success': False, 'message': f'Query failed: {str(e)}'}
    
    def get_documents(self):
        """Get list of uploaded documents"""
        try:
            response = requests.get(
                f"{self.api_url}/api/documents",
                params={'user_id': self.user_id},
                timeout=10
            )
            
            return response.json()
            
        except requests.exceptions.RequestException as e:
            return {'success': False, 'message': f'Failed to get documents: {str(e)}'}
    
    def get_session_info(self):
        """Get session information"""
        try:
            response = requests.get(
                f"{self.api_url}/api/session",
                params={'user_id': self.user_id},
                timeout=10
            )
            
            return response.json()
            
        except requests.exceptions.RequestException as e:
            return {'success': False, 'message': f'Failed to get session: {str(e)}'}
    
    def render_header(self):
        """Render the header"""
        st.title("⚖️ AI Legal Assistant")
        st.markdown("*Your AI-powered legal document analyzer and question-answering system*")
        
        # API Status indicator
        if st.session_state.api_status == 'running':
            st.success("🟢 API Status: Connected")
        elif st.session_state.api_status == 'offline':
            st.error("🔴 API Status: Offline - Please start the Flask server with `python run.py`")
        else:
            st.warning("🟡 API Status: Checking...")
    
    def render_sidebar(self):
        """Render the sidebar"""
        st.sidebar.header("📚 Document Management")
        
        # File uploader
        uploaded_file = st.sidebar.file_uploader(
            "Upload Legal Document",
            type=['pdf', 'docx', 'txt'],
            help="Upload PDF, DOCX, or TXT files up to 50MB"
        )
        
        if uploaded_file is not None:
            if st.sidebar.button("📤 Process Document"):
                with st.sidebar:
                    with st.spinner("Processing document..."):
                        result = self.upload_document(uploaded_file)
                        
                        if result.get('success', False):
                            st.success(f"✅ {uploaded_file.name} processed successfully!")
                            st.info(f"📊 Created {result.get('chunks_count', 0)} chunks")
                            
                            # Refresh document list
                            self._refresh_documents()
                        else:
                            st.error(f"❌ {result.get('message', 'Upload failed')}")
        
        # Document list
        st.sidebar.subheader("📋 Uploaded Documents")
        documents_result = self.get_documents()
        
        if documents_result.get('success', False):
            documents = documents_result.get('documents', [])
            st.session_state.uploaded_documents = documents
            
            if documents:
                for doc in documents:
                    st.sidebar.info(f"📄 {doc['file_name']}\n{doc['chunks_count']} chunks")
            else:
                st.sidebar.info("No documents uploaded yet")
        else:
            st.sidebar.error("Failed to load documents")
        
        # Session info
        st.sidebar.subheader("🔄 Session Info")
        session_result = self.get_session_info()
        
        if session_result.get('success', False):
            session = session_result.get('session', {})
            st.sidebar.info(f"👤 User: {self.user_id}")
            st.sidebar.info(f"💬 Messages: {session.get('message_count', 0)}")
            st.sidebar.info(f"📊 Queries: {session.get('metadata', {}).get('total_queries', 0)}")
        
        # Clear session button
        if st.sidebar.button("🗑️ Clear Session"):
            st.session_state.chat_history = []
            st.rerun()
    
    def render_chat_interface(self):
        """Render the main chat interface"""
        st.header("💬 Ask Your Legal Question")
        
        # Display chat history
        if st.session_state.chat_history:
            st.subheader("Conversation History")
            
            for i, chat in enumerate(st.session_state.chat_history):
                # User message
                with st.container():
                    st.markdown(f"**👤 You:** {chat['query']}")
                
                # Assistant response
                with st.container():
                    st.markdown(f"**🤖 Assistant:** {chat['response']['answer']}")
                    
                    # Show metadata
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.caption(f"📊 Confidence: {chat['response'].get('confidence', 'N/A').title()}")
                    with col2:
                        st.caption(f"🔍 Source: {chat['response'].get('origin', 'N/A')}")
                    with col3:
                        st.caption(f"⏱️ Time: {chat['response'].get('processing_time', 0)}s")
                    
                    # Show sources if available
                    sources = chat['response'].get('sources', [])
                    if sources:
                        with st.expander("📚 Sources"):
                            for source in sources:
                                if 'file_name' in source:
                                    st.write(f"📄 {source['file_name']} (chunk {source.get('chunk_id', 'N/A')})")
                                elif 'title' in source:
                                    st.write(f"🌐 {source['title']}")
                
                st.divider()
        
        # Use a form to handle query submission properly
        with st.form(key="query_form", clear_on_submit=True):
            st.subheader("Ask a Question")
            query = st.text_area(
                "Enter your legal question:",
                placeholder="e.g., What are the key elements of a valid contract?",
                height=100,
                help="Type your legal question here and click 'Ask Question' below."
            )
            
            col1, col2 = st.columns([3, 1])
            
            with col1:
                ask_button = st.form_submit_button("🔍 Ask Question", use_container_width=True)
            
            with col2:
                refresh_button = st.form_submit_button("🔄 Refresh", use_container_width=True)
        
        # Process the query if the ask button was pressed
        if ask_button and query.strip():
            self._process_query(query.strip())
        
        # Handle refresh
        if refresh_button:
            st.rerun()
    
    def _process_query(self, query):
        """Process a user query"""
        # Store the query to prevent duplicate processing
        if query == st.session_state.last_query:
            return
        
        st.session_state.last_query = query
        
        with st.spinner("🤔 Thinking..."):
            result = self.query_assistant(query)
            
            if result.get('success', False):
                # Add to chat history
                chat_entry = {
                    'query': query,
                    'response': result,
                    'timestamp': datetime.now().isoformat()
                }
                st.session_state.chat_history.append(chat_entry)
                
                # Show success message temporarily
                st.success("✅ Question answered!")
                time.sleep(1)
                
                # Rerun to show the new response
                st.rerun()
            else:
                st.error(f"❌ Error: {result.get('message', 'Query failed')}")
    
    def _refresh_documents(self):
        """Refresh the documents list"""
        documents_result = self.get_documents()
        if documents_result.get('success', False):
            st.session_state.uploaded_documents = documents_result.get('documents', [])
    
    def render_examples(self):
        """Render example queries"""
        st.subheader("💡 Example Questions")
        st.markdown("Click on any example question below to ask it:")
        
        examples = [
            "What are the essential elements of a valid contract?",
            "What is the difference between civil and criminal law?",
            "How long do I have to file a lawsuit?",
            "What are my rights as an employee?",
            "What should be included in a will?",
            "What is intellectual property law?"
        ]
        
        # Create two columns for better layout
        col1, col2 = st.columns(2)
        
        for i, example in enumerate(examples):
            # Alternate between columns
            current_col = col1 if i % 2 == 0 else col2
            
            with current_col:
                if st.button(example, key=f"example_{i}", use_container_width=True):
                    # Process the example query
                    self._process_query(example)
                    st.rerun()
    
    def render_footer(self):
        """Render footer information"""
        st.markdown("---")
        st.markdown("""
        **⚠️ Legal Disclaimer:** This AI assistant provides general legal information only. 
        It is not a substitute for professional legal advice. Always consult with a qualified 
        attorney for specific legal matters.
        """)
        
        with st.expander("ℹ️ About This System"):
            st.markdown("""
            This AI Legal Assistant uses:
            - **LangChain** for document processing and RAG pipeline
            - **Cohere** for embeddings and language model
            - **FAISS** for vector similarity search
            - **Tavily** for web search fallback
            - **Flask** for backend API
            - **Streamlit** for user interface
            
            The system follows a three-tier approach:
            1. Search your uploaded documents first
            2. Fall back to web search if no relevant documents
            3. Use general legal knowledge as final fallback
            """)
    
    def run(self):
        """Main application runner"""
        # Check API status
        if st.session_state.api_status == 'unknown':
            self.check_api_status()
        
        # Render components
        self.render_header()
        
        # Only show main interface if API is running
        if st.session_state.api_status == 'running':
            self.render_sidebar()
            
            # Main content area
            tab1, tab2 = st.tabs(["💬 Chat", "💡 Examples"])
            
            with tab1:
                self.render_chat_interface()
            
            with tab2:
                self.render_examples()
            
            self.render_footer()
        
        else:
            st.error("""
            ### 🚨 Backend API Not Running
            
            Please start the Flask API server first:
            
            ```bash
            python run.py
            ```
            
            Then refresh this page.
            """)
            
            if st.button("🔄 Check API Status"):
                self.check_api_status()
                st.rerun()

# Main execution
if __name__ == "__main__":
    app = StreamlitLegalAssistant()
    app.run()