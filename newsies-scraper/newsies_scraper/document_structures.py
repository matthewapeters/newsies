"""
newsies_scraper.document_structures
Document structures for the news scraper
"""
from typing import List, Dict, Any, Optional

class Document:
    """
    Document class for representing scraped news articles
    """
    def __init__(self, *args, **kwargs):
        self.url = kwargs.get("url")
        self.title = kwargs.get("title", "")
        self.content = kwargs.get("content", "")
        self.metadata = kwargs.get("metadata", {})
        self.sections = kwargs.get("sections", [])
        self.embeddings = kwargs.get("embeddings", {})
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert document to dictionary"""
        return {
            "url": self.url,
            "title": self.title,
            "content": self.content,
            "metadata": self.metadata,
            "sections": self.sections,
            "embeddings": self.embeddings
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Document':
        """Create document from dictionary"""
        return cls(**data)

    def __str__(self) -> str:
        return f"Document(url={self.url}, title={self.title[:50]}...)"
