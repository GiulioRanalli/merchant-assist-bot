"""
Intent Classification Module
Detect user intent for routing and specialized handling
"""

from typing import Dict, List, Tuple
import re


class IntentClassifier:
    """
    Classify user intents from messages.
    
    Uses keyword matching and pattern recognition
    to identify the user's intent.
    """
    
    def __init__(self):
        """Initialize intent classifier."""
        self.intent_patterns = {
            'chargeback': {
                'keywords': ['chargeback', 'dispute', 'disputed', 'reversal', 'contestar'],
                'patterns': [
                    r'customer\s+dispute',
                    r'bank\s+dispute',
                    r'fight\s+.*charge'
                ],
                'weight': 1.0
            },
            'refund': {
                'keywords': ['refund', 'return', 'money back', 'reimburse', 'credit back'],
                'patterns': [
                    r'give\s+.*back',
                    r'return\s+.*money',
                    r'process\s+.*refund'
                ],
                'weight': 1.0
            },
            'payment': {
                'keywords': ['payment', 'transaction', 'charge', 'card', 'pay', 'deposit'],
                'patterns': [
                    r'accept\s+.*payment',
                    r'card\s+declined',
                    r'payment\s+failed'
                ],
                'weight': 0.8
            },
            'fees': {
                'keywords': ['fee', 'fees', 'cost', 'pricing', 'rate', 'percentage'],
                'patterns': [
                    r'how\s+much.*charge',
                    r'transaction\s+fee',
                    r'processing\s+fee'
                ],
                'weight': 1.0
            },
            'inventory': {
                'keywords': ['inventory', 'stock', 'product', 'item', 'reorder', 'stockout'],
                'patterns': [
                    r'out\s+of\s+stock',
                    r'track\s+.*inventory',
                    r'manage\s+.*stock'
                ],
                'weight': 1.0
            },
            'sales': {
                'keywords': ['sales', 'sell', 'revenue', 'increase', 'boost', 'grow'],
                'patterns': [
                    r'increase\s+.*sales',
                    r'boost\s+.*revenue',
                    r'more\s+.*customers'
                ],
                'weight': 1.0
            },
            'technical': {
                'keywords': ['error', 'bug', 'issue', 'problem', 'not working', 'broken'],
                'patterns': [
                    r'doesn\'t\s+work',
                    r'having\s+.*issue',
                    r'technical\s+problem'
                ],
                'weight': 0.9
            },
            'account': {
                'keywords': ['account', 'login', 'password', 'settings', 'profile'],
                'patterns': [
                    r'can\'t\s+.*login',
                    r'reset\s+.*password',
                    r'account\s+.*settings'
                ],
                'weight': 1.0
            },
            'greeting': {
                'keywords': ['hello', 'hi', 'hey', 'good morning', 'good afternoon'],
                'patterns': [
                    r'^hi\b',
                    r'^hello\b',
                    r'^hey\b'
                ],
                'weight': 0.5
            },
            'general': {
                'keywords': ['help', 'question', 'how', 'what', 'can you'],
                'patterns': [
                    r'can\s+you\s+help',
                    r'i\s+have\s+a\s+question'
                ],
                'weight': 0.3
            }
        }
    
    def classify(self, message: str) -> Tuple[str, float]:
        """
        Classify the intent of a message.
        
        Args:
            message: User message
            
        Returns:
            Tuple of (intent, confidence)
        """
        message_lower = message.lower()
        scores = {}
        
        for intent, config in self.intent_patterns.items():
            score = 0.0
            
            # Check keywords
            for keyword in config['keywords']:
                if keyword in message_lower:
                    score += 1.0
            
            # Check patterns
            for pattern in config['patterns']:
                if re.search(pattern, message_lower):
                    score += 1.5
            
            # Apply weight
            score *= config['weight']
            
            if score > 0:
                scores[intent] = score
        
        if not scores:
            return 'general', 0.5
        
        # Get highest scoring intent
        best_intent = max(scores, key=scores.get)
        max_score = scores[best_intent]
        
        # Normalize confidence
        total_score = sum(scores.values())
        confidence = max_score / total_score if total_score > 0 else 0.5
        
        return best_intent, min(confidence, 1.0)
    
    def get_all_intents(self) -> List[str]:
        """Get list of all supported intents."""
        return list(self.intent_patterns.keys())
    
    def add_intent(
        self,
        name: str,
        keywords: List[str],
        patterns: List[str] = None,
        weight: float = 1.0
    ):
        """
        Add a new intent to the classifier.
        
        Args:
            name: Intent name
            keywords: Keywords for this intent
            patterns: Regex patterns for this intent
            weight: Importance weight
        """
        self.intent_patterns[name] = {
            'keywords': keywords,
            'patterns': patterns or [],
            'weight': weight
        }


class EntityExtractor:
    """
    Extract entities from user messages.
    
    Identifies specific values like amounts, dates,
    and identifiers.
    """
    
    def __init__(self):
        """Initialize entity extractor."""
        self.patterns = {
            'amount': r'\$?\d+(?:\.\d{2})?',
            'date': r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}',
            'transaction_id': r'[A-Z0-9]{8,}',
            'email': r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}',
            'phone': r'\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
        }
    
    def extract(self, message: str) -> Dict[str, List[str]]:
        """
        Extract entities from a message.
        
        Args:
            message: User message
            
        Returns:
            Dictionary of entity types to values
        """
        entities = {}
        
        for entity_type, pattern in self.patterns.items():
            matches = re.findall(pattern, message)
            if matches:
                entities[entity_type] = matches
        
        return entities
