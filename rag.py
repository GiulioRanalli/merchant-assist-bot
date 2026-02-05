"""
RAG (Retrieval-Augmented Generation) Module
Knowledge retrieval for accurate responses
"""

import os
import json
from typing import Dict, List, Optional
from dataclasses import dataclass
import numpy as np


@dataclass
class Document:
    """Container for a knowledge document."""
    id: str
    content: str
    source: str
    category: str
    embedding: Optional[np.ndarray] = None


class KnowledgeBase:
    """
    Knowledge base for retrieval-augmented generation.
    
    Stores and retrieves relevant documents to provide
    context for LLM responses.
    """
    
    def __init__(self, knowledge_path: Optional[str] = None):
        """
        Initialize knowledge base.
        
        Args:
            knowledge_path: Path to knowledge documents
        """
        self.documents: List[Document] = []
        self.embeddings = None
        
        # Load default knowledge if no path provided
        if knowledge_path and os.path.exists(knowledge_path):
            self.load_from_path(knowledge_path)
        else:
            self._load_default_knowledge()
    
    def _load_default_knowledge(self):
        """Load default merchant support knowledge."""
        default_docs = [
            {
                "id": "chargeback_1",
                "content": """A chargeback occurs when a customer disputes a charge with their bank. 
                To respond: 1) Review the reason code, 2) Gather evidence like receipts and delivery proof, 
                3) Submit your response through your payment dashboard within the deadline (usually 7-10 days), 
                4) Monitor the outcome. Common reasons include fraud, product not received, or product not as described.""",
                "source": "Payment Support FAQ",
                "category": "chargebacks"
            },
            {
                "id": "refund_1",
                "content": """To process a refund: 1) Go to your Transactions or Sales history, 
                2) Find the original transaction, 3) Click 'Refund' and enter the amount (full or partial), 
                4) Confirm the refund. Refunds typically take 5-10 business days to appear on the customer's statement. 
                You can only refund up to the original transaction amount.""",
                "source": "Payment Support FAQ",
                "category": "refunds"
            },
            {
                "id": "fees_1",
                "content": """Payment processing fees typically include: 1) Per-transaction fee (usually 2.6% + $0.10 for card-present), 
                2) Online transaction fee (usually 2.9% + $0.30), 3) No monthly fees for basic plans. 
                Fees are deducted from each transaction before deposit. View your fee schedule in Settings > Account.""",
                "source": "Pricing FAQ",
                "category": "fees"
            },
            {
                "id": "deposits_1",
                "content": """Deposits are typically processed within 1-2 business days for most merchants. 
                Factors affecting timing: 1) Bank processing times, 2) Weekends and holidays, 3) Account verification status. 
                You can view pending deposits in your Dashboard. Instant deposits may be available for a small fee.""",
                "source": "Payment Support FAQ",
                "category": "deposits"
            },
            {
                "id": "inventory_1",
                "content": """Effective inventory management tips: 1) Set reorder points for each product, 
                2) Track inventory turnover to identify slow-moving items, 3) Use ABC analysis to prioritize high-value items, 
                4) Conduct regular inventory counts, 5) Use forecasting to predict demand. 
                Most POS systems offer inventory tracking features.""",
                "source": "Business Operations Guide",
                "category": "inventory"
            },
            {
                "id": "sales_1",
                "content": """Strategies to increase sales: 1) Run limited-time promotions to create urgency, 
                2) Implement a loyalty program to encourage repeat purchases, 3) Upsell and cross-sell related products, 
                4) Optimize your checkout process to reduce abandonment, 5) Use email marketing to reach past customers, 
                6) Leverage social media for promotion, 7) Collect and display customer reviews.""",
                "source": "Business Growth Guide",
                "category": "sales"
            },
            {
                "id": "dispute_prevention_1",
                "content": """Prevent chargebacks and disputes: 1) Use clear business descriptors on statements, 
                2) Provide detailed receipts and order confirmations, 3) Ship with tracking and delivery confirmation, 
                4) Respond quickly to customer inquiries, 5) Have a clear refund policy displayed, 
                6) Use fraud prevention tools like AVS and CVV verification.""",
                "source": "Risk Management Guide",
                "category": "chargebacks"
            },
            {
                "id": "customer_service_1",
                "content": """Customer service best practices: 1) Respond to inquiries within 24 hours, 
                2) Be empathetic and solution-oriented, 3) Empower staff to resolve issues, 
                4) Follow up after resolving problems, 5) Collect feedback to improve, 
                6) Train staff on common issues and solutions.""",
                "source": "Business Operations Guide",
                "category": "customer_service"
            }
        ]
        
        for doc in default_docs:
            self.documents.append(Document(**doc))
        
        # Generate simple embeddings
        self._generate_embeddings()
    
    def load_from_path(self, path: str):
        """Load documents from a directory or file."""
        if os.path.isfile(path):
            with open(path, 'r') as f:
                docs = json.load(f)
                for doc in docs:
                    self.documents.append(Document(**doc))
        elif os.path.isdir(path):
            for filename in os.listdir(path):
                if filename.endswith('.json'):
                    filepath = os.path.join(path, filename)
                    with open(filepath, 'r') as f:
                        doc = json.load(f)
                        self.documents.append(Document(**doc))
        
        self._generate_embeddings()
    
    def _generate_embeddings(self):
        """Generate simple TF-IDF-like embeddings."""
        # Build vocabulary
        vocab = set()
        for doc in self.documents:
            words = doc.content.lower().split()
            vocab.update(words)
        
        self.vocab = list(vocab)
        self.vocab_index = {w: i for i, w in enumerate(self.vocab)}
        
        # Generate embeddings
        for doc in self.documents:
            embedding = np.zeros(len(self.vocab))
            words = doc.content.lower().split()
            for word in words:
                if word in self.vocab_index:
                    embedding[self.vocab_index[word]] += 1
            # Normalize
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            doc.embedding = embedding
    
    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        category: Optional[str] = None
    ) -> List[Dict]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Search query
            top_k: Number of documents to return
            category: Optional category filter
            
        Returns:
            List of relevant documents
        """
        # Generate query embedding
        query_embedding = np.zeros(len(self.vocab))
        words = query.lower().split()
        for word in words:
            if word in self.vocab_index:
                query_embedding[self.vocab_index[word]] += 1
        
        norm = np.linalg.norm(query_embedding)
        if norm > 0:
            query_embedding = query_embedding / norm
        
        # Calculate similarities
        similarities = []
        for doc in self.documents:
            if category and doc.category != category:
                continue
            
            if doc.embedding is not None:
                sim = np.dot(query_embedding, doc.embedding)
                similarities.append((doc, sim))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Return top-k
        results = []
        for doc, sim in similarities[:top_k]:
            results.append({
                'id': doc.id,
                'content': doc.content,
                'source': doc.source,
                'category': doc.category,
                'similarity': float(sim)
            })
        
        return results
    
    def add_document(
        self,
        content: str,
        source: str,
        category: str,
        doc_id: Optional[str] = None
    ):
        """
        Add a new document to the knowledge base.
        
        Args:
            content: Document content
            source: Source attribution
            category: Document category
            doc_id: Optional document ID
        """
        doc_id = doc_id or f"doc_{len(self.documents)}"
        
        doc = Document(
            id=doc_id,
            content=content,
            source=source,
            category=category
        )
        
        # Generate embedding
        embedding = np.zeros(len(self.vocab))
        words = content.lower().split()
        for word in words:
            if word in self.vocab_index:
                embedding[self.vocab_index[word]] += 1
        
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        doc.embedding = embedding
        
        self.documents.append(doc)
    
    def get_categories(self) -> List[str]:
        """Get all document categories."""
        return list(set(doc.category for doc in self.documents))
    
    def get_document_count(self) -> int:
        """Get total document count."""
        return len(self.documents)
