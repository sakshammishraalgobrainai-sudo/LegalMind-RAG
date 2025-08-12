"""
Session Management Module for AI Legal Assistant
Handles per-user memory, conversation history, and contextual interactions
"""

import time
import uuid
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
from collections import deque

from config import Config

class ConversationMessage:
    """Individual conversation message with metadata"""
    
    def __init__(self, role: str, content: str, timestamp: datetime = None, metadata: Dict = None):
        self.role = role  # 'user' or 'assistant'
        self.content = content
        self.timestamp = timestamp or datetime.now()
        self.metadata = metadata or {}
        self.message_id = str(uuid.uuid4())
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert message to dictionary"""
        return {
            'message_id': self.message_id,
            'role': self.role,
            'content': self.content,
            'timestamp': self.timestamp.isoformat(),
            'metadata': self.metadata
        }
    
    def is_recent(self, minutes: int = 30) -> bool:
        """Check if message is recent"""
        return datetime.now() - self.timestamp < timedelta(minutes=minutes)

class UserSession:
    """Individual user session with conversation history and context"""
    
    def __init__(self, user_id: str, session_id: str = None):
        self.user_id = user_id
        self.session_id = session_id or str(uuid.uuid4())
        self.created_at = datetime.now()
        self.last_activity = datetime.now()
        
        # Conversation history with size limit
        self.messages = deque(maxlen=Config.MAX_MEMORY_MESSAGES * 2)  # user + assistant pairs
        
        # Session metadata
        self.metadata = {
            'total_queries': 0,
            'document_queries': 0,
            'web_queries': 0,
            'llm_queries': 0,
            'uploaded_documents': [],
            'session_topics': [],
            'last_context_used': None
        }
        
        # Context tracking for follow-up questions
        self.current_context = {
            'last_query': '',
            'last_sources': [],
            'last_origin': '',
            'active_topics': [],
            'context_window': []
        }
    
    def add_message(self, role: str, content: str, metadata: Dict = None) -> str:
        """Add message to conversation history"""
        message = ConversationMessage(role, content, metadata=metadata)
        self.messages.append(message)
        self.last_activity = datetime.now()
        
        # Update session metadata
        if role == 'user':
            self.metadata['total_queries'] += 1
        
        return message.message_id
    
    def get_recent_context(self, max_messages: int = None) -> List[Dict]:
        """Get recent conversation context for follow-up questions"""
        max_messages = max_messages or Config.MAX_MEMORY_MESSAGES
        
        # Get recent messages
        recent_messages = list(self.messages)[-max_messages:]
        return [msg.to_dict() for msg in recent_messages]
    
    def update_query_context(self, query: str, response_data: Dict):
        """Update context after processing a query"""
        self.current_context.update({
            'last_query': query,
            'last_sources': response_data.get('sources', []),
            'last_origin': response_data.get('origin', ''),
            'last_confidence': response_data.get('confidence', 'low')
        })
        
        # Track origin statistics
        origin = response_data.get('origin', '').lower()
        if 'document' in origin:
            self.metadata['document_queries'] += 1
        elif 'web' in origin:
            self.metadata['web_queries'] += 1
        else:
            self.metadata['llm_queries'] += 1
        
        # Extract and track topics (simple keyword extraction)
        self._extract_topics(query)
    
    def _extract_topics(self, query: str):
        """Extract topics from query for session tracking"""
        legal_keywords = [
            'contract', 'agreement', 'liability', 'lawsuit', 'court', 'judge',
            'property', 'copyright', 'trademark', 'patent', 'employment',
            'divorce', 'custody', 'criminal', 'civil', 'constitutional',
            'corporate', 'business', 'tax', 'estate', 'will', 'trust'
        ]
        
        query_lower = query.lower()
        found_topics = [keyword for keyword in legal_keywords if keyword in query_lower]
        
        for topic in found_topics:
            if topic not in self.metadata['session_topics']:
                self.metadata['session_topics'].append(topic)
        
        # Keep only recent topics (last 5)
        self.metadata['session_topics'] = self.metadata['session_topics'][-5:]
    
    def is_follow_up_question(self, query: str) -> bool:
        """Detect if current query is a follow-up to previous conversation"""
        follow_up_indicators = [
            'what about', 'and also', 'furthermore', 'additionally',
            'can you explain more', 'tell me more', 'what else',
            'in that case', 'regarding that', 'about the same',
            'similar to', 'like the previous', 'as mentioned'
        ]
        
        query_lower = query.lower()
        
        # Check for follow-up indicators
        has_indicators = any(indicator in query_lower for indicator in follow_up_indicators)
        
        # Check for pronouns without clear antecedents (indicating reference to previous context)
        pronouns = ['it', 'this', 'that', 'they', 'them', 'these', 'those']
        has_contextual_pronouns = any(f' {pronoun} ' in f' {query_lower} ' for pronoun in pronouns)
        
        # Check if query is much shorter (likely a follow-up)
        is_short_query = len(query.split()) < 5 and len(self.messages) > 0
        
        return has_indicators or (has_contextual_pronouns and len(self.messages) > 0) or is_short_query
    
    def get_contextual_prompt_addition(self) -> str:
        """Get additional context for follow-up questions"""
        if not self.messages:
            return ""
        
        # Get last few exchanges
        recent_context = self.get_recent_context(4)  # Last 2 exchanges
        
        context_parts = []
        context_parts.append("Previous conversation context:")
        
        for msg in recent_context:
            role = msg['role'].title()
            content = msg['content'][:200] + "..." if len(msg['content']) > 200 else msg['content']
            context_parts.append(f"{role}: {content}")
        
        if self.current_context['last_sources']:
            context_parts.append(f"\nPrevious sources: {', '.join([s.get('file_name', s.get('title', 'Unknown')) for s in self.current_context['last_sources']])}")
        
        return "\n".join(context_parts)
    
    def is_expired(self) -> bool:
        """Check if session has expired"""
        expiry_time = datetime.now() - timedelta(minutes=Config.SESSION_TIMEOUT_MINUTES)
        return self.last_activity < expiry_time
    
    def get_session_summary(self) -> Dict[str, Any]:
        """Get session summary information"""
        return {
            'session_id': self.session_id,
            'user_id': self.user_id,
            'created_at': self.created_at.isoformat(),
            'last_activity': self.last_activity.isoformat(),
            'message_count': len(self.messages),
            'metadata': self.metadata,
            'current_topics': self.metadata['session_topics'],
            'is_expired': self.is_expired()
        }

class SessionManager:
    """Manages multiple user sessions and conversation contexts"""
    
    def __init__(self):
        """Initialize session manager"""
        self.sessions: Dict[str, UserSession] = {}
        self.user_to_session: Dict[str, str] = {}  # Map user_id to current session_id
        
        # Cleanup task tracking
        self.last_cleanup = time.time()
        self.cleanup_interval = 3600  # 1 hour
    
    def create_session(self, user_id: str) -> str:
        """Create new session for user"""
        # End existing session if any
        if user_id in self.user_to_session:
            old_session_id = self.user_to_session[user_id]
            if old_session_id in self.sessions:
                print(f"Ending previous session {old_session_id} for user {user_id}")
        
        # Create new session
        session = UserSession(user_id)
        self.sessions[session.session_id] = session
        self.user_to_session[user_id] = session.session_id
        
        print(f"Created new session {session.session_id} for user {user_id}")
        return session.session_id
    
    def get_session(self, user_id: str) -> Optional[UserSession]:
        """Get current session for user"""
        if user_id not in self.user_to_session:
            # Create new session if none exists
            session_id = self.create_session(user_id)
            return self.sessions[session_id]
        
        session_id = self.user_to_session[user_id]
        session = self.sessions.get(session_id)
        
        if session and session.is_expired():
            # Create new session if expired
            print(f"Session {session_id} expired for user {user_id}")
            session_id = self.create_session(user_id)
            return self.sessions[session_id]
        
        return session
    
    def add_interaction(self, user_id: str, query: str, response_data: Dict) -> Dict[str, Any]:
        """Add user interaction to session"""
        session = self.get_session(user_id)
        
        # Add user message
        user_msg_id = session.add_message('user', query)
        
        # Add assistant response with metadata
        assistant_metadata = {
            'origin': response_data.get('origin', ''),
            'confidence': response_data.get('confidence', 'low'),
            'sources_count': len(response_data.get('sources', [])),
            'processing_time': response_data.get('processing_time', 0)
        }
        
        assistant_msg_id = session.add_message(
            'assistant', 
            response_data.get('answer', ''),
            metadata=assistant_metadata
        )
        
        # Update session context
        session.update_query_context(query, response_data)
        
        return {
            'session_id': session.session_id,
            'user_message_id': user_msg_id,
            'assistant_message_id': assistant_msg_id,
            'is_follow_up': session.is_follow_up_question(query)
        }
    
    def get_contextual_query_info(self, user_id: str, query: str) -> Dict[str, Any]:
        """Get contextual information for processing a query"""
        session = self.get_session(user_id)
        
        is_follow_up = session.is_follow_up_question(query)
        contextual_prompt = ""
        
        if is_follow_up:
            contextual_prompt = session.get_contextual_prompt_addition()
        
        return {
            'session_id': session.session_id,
            'is_follow_up': is_follow_up,
            'contextual_prompt': contextual_prompt,
            'conversation_history': session.get_recent_context(3),
            'session_topics': session.metadata['session_topics'],
            'last_sources': session.current_context.get('last_sources', [])
        }
    
    def cleanup_expired_sessions(self):
        """Remove expired sessions"""
        current_time = time.time()
        
        # Only cleanup periodically
        if current_time - self.last_cleanup < self.cleanup_interval:
            return
        
        expired_sessions = []
        for session_id, session in self.sessions.items():
            if session.is_expired():
                expired_sessions.append(session_id)
        
        # Remove expired sessions
        for session_id in expired_sessions:
            session = self.sessions[session_id]
            user_id = session.user_id
            
            del self.sessions[session_id]
            if user_id in self.user_to_session and self.user_to_session[user_id] == session_id:
                del self.user_to_session[user_id]
            
            print(f"Cleaned up expired session {session_id} for user {user_id}")
        
        self.last_cleanup = current_time
        print(f"Session cleanup completed. Removed {len(expired_sessions)} expired sessions.")
    
    def get_user_sessions_summary(self, user_id: str) -> Dict[str, Any]:
        """Get summary of user's current session"""
        session = self.get_session(user_id)
        return session.get_session_summary()
    
    def get_all_sessions_summary(self) -> Dict[str, Any]:
        """Get summary of all active sessions"""
        # Cleanup first
        self.cleanup_expired_sessions()
        
        return {
            'total_sessions': len(self.sessions),
            'active_users': len(self.user_to_session),
            'sessions': [session.get_session_summary() for session in self.sessions.values()]
        }

# Test function
def test_session_manager():
    """Test function for session manager"""
    manager = SessionManager()
    
    # Test session creation
    user_id = "test_user"
    session_id = manager.create_session(user_id)
    print(f"Created session: {session_id}")
    
    # Test adding interactions
    query1 = "What is a contract?"
    response1 = {
        'answer': 'A contract is a legally binding agreement...',
        'origin': 'Document',
        'confidence': 'high',
        'sources': [{'file_name': 'contracts.pdf'}]
    }
    
    interaction1 = manager.add_interaction(user_id, query1, response1)
    print(f"Interaction 1: {interaction1}")
    
    # Test follow-up question
    query2 = "What about verbal contracts?"
    context_info = manager.get_contextual_query_info(user_id, query2)
    print(f"Context info for follow-up: {context_info}")
    
    # Test session summary
    summary = manager.get_user_sessions_summary(user_id)
    print(f"Session summary: {summary}")

if __name__ == "__main__":
    test_session_manager()