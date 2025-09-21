"""
newsies_trainer.ap_news.article
AP News article data model for training
"""
from typing import Dict, Any, Optional, List
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
import json


@dataclass
class Article:
    """
    Represents a news article for training purposes
    """
    # Required fields
    title: str
    content: str
    url: str
    date: str
    source: str = "AP News"
    
    # Optional fields with defaults
    id: Optional[str] = None
    summary: Optional[str] = None
    authors: List[str] = field(default_factory=list)
    categories: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    entities: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Generate an ID if one wasn't provided"""
        if self.id is None:
            # Create a simple ID from the URL hash and date
            self.id = f"{hash(self.url) & 0xFFFFFFFF:08x}_{self.date}"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert article to dictionary"""
        return {
            'id': self.id,
            'title': self.title,
            'content': self.content,
            'url': self.url,
            'date': self.date,
            'source': self.source,
            'summary': self.summary,
            'authors': self.authors,
            'categories': self.categories,
            'keywords': self.keywords,
            'entities': self.entities,
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Article':
        """Create Article from dictionary"""
        return cls(**data)
    
    def to_json(self, filepath: str = None) -> Optional[str]:
        """
        Serialize article to JSON
        
        Args:
            filepath: If provided, save to this file
            
        Returns:
            JSON string if filepath is None, else None
        """
        data = self.to_dict()
        if filepath:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            return None
        return json.dumps(data, indent=2, ensure_ascii=False)
    
    @classmethod
    def from_json(cls, json_str: str = None, filepath: str = None) -> 'Article':
        """
        Create Article from JSON string or file
        
        Args:
            json_str: JSON string to parse
            filepath: Path to JSON file to load
            
        Returns:
            Article instance
            
        Raises:
            ValueError: If neither json_str nor filepath is provided
        """
        if json_str is not None:
            data = json.loads(json_str)
        elif filepath is not None:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
        else:
            raise ValueError("Either json_str or filepath must be provided")
            
        return cls.from_dict(data)
    
    def __str__(self) -> str:
        """String representation of the article"""
        return f"{self.title} ({self.date}) - {self.source}"
    
    def __repr__(self) -> str:
        """Official string representation"""
        return f"Article(id='{self.id}', title='{self.title[:30]}...', date='{self.date}')"


# Export the public API
__all__ = ['Article']
