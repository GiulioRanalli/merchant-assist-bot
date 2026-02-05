"""
Conversation Memory Module
Manages conversation history and context
"""

from typing import Dict, List, Optional
from datetime import datetime
from collections import defaultdict


class ConversationMemory:
    """
    Manages conversation history for multi-turn dialogues.
    
    Stores and retrieves conversation turns with
    support for multiple sessions.
    """
    
    def __init__(self, max_turns: int = 20):
        """
        Initialize conversation memory.
        
        Args:
            max_turns: Maximum turns to store per session
        """
        self.max_turns = max_turns
        self.sessions: Dict[str, List[Dict]] = defaultdict(list)
        self.metadata: Dict[str, Dict] = defaultdict(dict)
    
    def add_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str
    ):
        """
        Add a conversation turn.
        
        Args:
            session_id: Session identifier
            user_message: User's message
            assistant_message: Assistant's response
        """
        turn = {
            'user': user_message,
            'assistant': assistant_message,
            'timestamp': datetime.now().isoformat()
        }
        
        self.sessions[session_id].append(turn)
        
        # Trim if exceeds max turns
        if len(self.sessions[session_id]) > self.max_turns:
            self.sessions[session_id] = self.sessions[session_id][-self.max_turns:]
        
        # Update metadata
        self.metadata[session_id]['last_activity'] = datetime.now().isoformat()
        self.metadata[session_id]['turn_count'] = len(self.sessions[session_id])
    
    def get_history(
        self,
        session_id: str,
        max_turns: Optional[int] = None
    ) -> List[Dict]:
        """
        Get conversation history for a session.
        
        Args:
            session_id: Session identifier
            max_turns: Maximum turns to return
            
        Returns:
            List of conversation turns
        """
        history = self.sessions.get(session_id, [])
        
        if max_turns:
            return history[-max_turns:]
        
        return history
    
    def get_last_turn(self, session_id: str) -> Optional[Dict]:
        """Get the last conversation turn."""
        history = self.sessions.get(session_id, [])
        return history[-1] if history else None
    
    def clear(self, session_id: str):
        """Clear conversation history for a session."""
        if session_id in self.sessions:
            del self.sessions[session_id]
        if session_id in self.metadata:
            del self.metadata[session_id]
    
    def get_context_window(
        self,
        session_id: str,
        max_tokens: int = 2000
    ) -> str:
        """
        Get conversation history as a context string.
        
        Args:
            session_id: Session identifier
            max_tokens: Maximum tokens (estimated)
            
        Returns:
            Formatted conversation context
        """
        history = self.get_history(session_id)
        
        if not history:
            return ""
        
        # Build context string
        context_parts = []
        total_chars = 0
        max_chars = max_tokens * 4  # Rough estimate
        
        # Work backwards to get most recent context
        for turn in reversed(history):
            turn_text = f"User: {turn['user']}\nAssistant: {turn['assistant']}"
            
            if total_chars + len(turn_text) > max_chars:
                break
            
            context_parts.insert(0, turn_text)
            total_chars += len(turn_text)
        
        return "\n\n".join(context_parts)
    
    def get_session_summary(self, session_id: str) -> Dict:
        """
        Get summary information about a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            Dictionary with session summary
        """
        history = self.sessions.get(session_id, [])
        metadata = self.metadata.get(session_id, {})
        
        return {
            'session_id': session_id,
            'turn_count': len(history),
            'last_activity': metadata.get('last_activity'),
            'first_message': history[0]['user'] if history else None,
            'last_message': history[-1]['user'] if history else None
        }
    
    def get_all_sessions(self) -> List[str]:
        """Get list of all session IDs."""
        return list(self.sessions.keys())
    
    def search_history(
        self,
        session_id: str,
        query: str
    ) -> List[Dict]:
        """
        Search conversation history for a query.
        
        Args:
            session_id: Session identifier
            query: Search query
            
        Returns:
            List of matching turns
        """
        history = self.sessions.get(session_id, [])
        query_lower = query.lower()
        
        matches = []
        for turn in history:
            if (query_lower in turn['user'].lower() or 
                query_lower in turn['assistant'].lower()):
                matches.append(turn)
        
        return matches


class SessionManager:
    """
    Manages multiple conversation sessions.
    
    Handles session creation, cleanup, and metadata.
    """
    
    def __init__(self, session_timeout_hours: int = 24):
        """
        Initialize session manager.
        
        Args:
            session_timeout_hours: Hours before session expires
        """
        self.memory = ConversationMemory()
        self.session_timeout_hours = session_timeout_hours
    
    def get_or_create_session(self, session_id: str) -> str:
        """
        Get existing session or create new one.
        
        Args:
            session_id: Requested session ID
            
        Returns:
            Active session ID
        """
        # Check if session exists and is active
        if session_id in self.memory.sessions:
            return session_id
        
        # Create new session
        self.memory.metadata[session_id] = {
            'created': datetime.now().isoformat(),
            'last_activity': datetime.now().isoformat()
        }
        
        return session_id
    
    def cleanup_expired_sessions(self):
        """Remove expired sessions."""
        from datetime import timedelta
        
        cutoff = datetime.now() - timedelta(hours=self.session_timeout_hours)
        
        expired = []
        for session_id, metadata in self.memory.metadata.items():
            last_activity = metadata.get('last_activity')
            if last_activity:
                activity_time = datetime.fromisoformat(last_activity)
                if activity_time < cutoff:
                    expired.append(session_id)
        
        for session_id in expired:
            self.memory.clear(session_id)
    
    def get_active_session_count(self) -> int:
        """Get count of active sessions."""
        return len(self.memory.sessions)
