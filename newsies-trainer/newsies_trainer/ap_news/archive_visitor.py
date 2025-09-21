"""
newsies_trainer.ap_news.archive_visitor
Visitor pattern implementation for processing archive data
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, TypeVar, Generic
from pathlib import Path
import json

T = TypeVar('T')

class ArchiveVisitor(ABC, Generic[T]):
    """
    Abstract base class for visitors that process archive data
    """
    
    @abstractmethod
    def visit_article(self, article: Dict[str, Any]) -> Optional[T]:
        """
        Process a single article
        
        Args:
            article: Article data as a dictionary
            
        Returns:
            Result of processing the article, or None if no result
        """
        pass
    
    def visit_directory(self, directory: str, limit: int = None) -> List[T]:
        """
        Process all articles in a directory
        
        Args:
            directory: Directory containing article JSON files
            limit: Maximum number of articles to process
            
        Returns:
            List of results from processing articles
        """
        results = []
        count = 0
        
        for file_path in Path(directory).rglob('*.json'):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    article = json.load(f)
                    result = self.visit_article(article)
                    if result is not None:
                        results.append(result)
                        count += 1
                        if limit and count >= limit:
                            break
            except (json.JSONDecodeError, IOError) as e:
                print(f"Error processing {file_path}: {e}")
                continue
        
        return results


class SummarizeVisitor(ArchiveVisitor[Dict[str, Any]]):
    """
    Visitor that generates summaries for articles
    """
    def __init__(self, model_name: str = "facebook/bart-large-cnn"):
        """
        Initialize the summarization visitor
        
        Args:
            model_name: Name of the summarization model to use
        """
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
    
    def _load_model(self):
        """Lazily load the summarization model"""
        from transformers import pipeline
        self.summarizer = pipeline("summarization", model=self.model_name)
    
    def visit_article(self, article: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Generate a summary for an article
        
        Args:
            article: Article data
            
        Returns:
            Dictionary containing the article ID and its summary
        """
        if not article.get('text'):
            return None
            
        if self.summarizer is None:
            self._load_model()
            
        # Generate summary (first 1024 chars to avoid very long inputs)
        text = article['text'][:1024]
        summary = self.summarizer(text, max_length=150, min_length=30, do_sample=False)[0]['summary_text']
        
        return {
            'id': article.get('id', ''),
            'url': article.get('url', ''),
            'title': article.get('title', ''),
            'summary': summary
        }


# Export the main classes
__all__ = ['ArchiveVisitor', 'SummarizeVisitor']
