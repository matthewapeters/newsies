"""
newsies_trainer.ap_news
AP News data handling for model training
"""
from typing import List, Dict, Any, Optional, Generator, TypeVar, Generic, Type
import os
import json
from datetime import datetime

# Import archive_visitor components
from .archive_visitor import ArchiveVisitor, SummarizeVisitor

class Archive:
    """
    Class for handling AP News archive data for training
    """
    def __init__(self, data_dir: str = None):
        """
        Initialize the archive with a data directory
        
        Args:
            data_dir: Directory containing training data files
        """
        self.data_dir = data_dir or os.getenv('TRAINING_DATA_DIR', 'data/training')
        os.makedirs(self.data_dir, exist_ok=True)
    
    def get_articles(self, limit: int = None, **filters) -> Generator[Dict[str, Any], None, None]:
        """
        Get articles from the archive with optional filtering
        
        Args:
            limit: Maximum number of articles to return
            **filters: Additional filters (e.g., date ranges, sections)
            
        Yields:
            Dict containing article data
        """
        count = 0
        for root, _, files in os.walk(self.data_dir):
            for file in files:
                if not file.endswith('.json'):
                    continue
                    
                filepath = os.path.join(root, file)
                with open(filepath, 'r', encoding='utf-8') as f:
                    try:
                        article = json.load(f)
                        # Apply filters if provided
                        if self._matches_filters(article, filters):
                            yield article
                            count += 1
                            if limit and count >= limit:
                                return
                    except json.JSONDecodeError:
                        continue
    
    def _matches_filters(self, article: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        """Check if an article matches all provided filters"""
        for key, value in filters.items():
            if key not in article or article[key] != value:
                return False
        return True
    
    def add_article(self, article_data: Dict[str, Any]) -> str:
        """
        Add an article to the archive
        
        Args:
            article_data: Dictionary containing article data
            
        Returns:
            Path to the saved article file
        """
        # Generate a filename based on the article's date and a hash of its URL
        article_date = article_data.get('date', datetime.now().strftime('%Y%m%d'))
        url_hash = str(hash(article_data.get('url', str(datetime.now().timestamp()))))
        filename = f"{article_date}_{url_hash[-8:]}.json"
        
        # Create date-based subdirectory
        date_dir = os.path.join(self.data_dir, article_date[:6])  # YYYYMM
        os.makedirs(date_dir, exist_ok=True)
        
        # Save article as JSON
        filepath = os.path.join(date_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(article_data, f, indent=2, ensure_ascii=False)
            
        return filepath


def get_archive(data_dir: str = None) -> Archive:
    """
    Get an Archive instance with the specified data directory
    
    Args:
        data_dir: Directory containing training data files
        
    Returns:
        Archive instance
    """
    return Archive(data_dir)

# Export the public API
__all__ = [
    'Archive', 
    'get_archive',
    'ArchiveVisitor',
    'SummarizeVisitor'
]
