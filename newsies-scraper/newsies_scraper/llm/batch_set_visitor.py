"""
newsies_scraper.llm.batch_set_visitor
Visitor pattern implementation for batch processing of documents
"""
from typing import Any, Dict, List, Optional, Union, TypeVar, Generic, Type
from abc import ABC, abstractmethod
from dataclasses import dataclass
import logging

# Type variable for the element type
T = TypeVar('T')

class Visitor(ABC, Generic[T]):
    """Abstract base class for visitors that process elements"""
    
    @abstractmethod
    def visit(self, element: T, *args, **kwargs) -> Any:
        """Process a single element"""
        pass


class BatchSetVisitor(Visitor[T]):
    """
    Visitor that processes elements in batches.
    
    This visitor collects elements into batches and processes them together.
    """
    
    def __init__(self, batch_size: int = 32):
        """
        Initialize the batch visitor
        
        Args:
            batch_size: Number of elements to process in each batch
        """
        self.batch_size = batch_size
        self._current_batch: List[T] = []
        self._results: List[Any] = []
        self.logger = logging.getLogger(__name__)
    
    def visit(self, element: T, *args, **kwargs) -> None:
        """
        Add an element to the current batch and process if batch is full
        
        Args:
            element: The element to process
            *args: Additional arguments to pass to process_batch
            **kwargs: Additional keyword arguments to pass to process_batch
        """
        self._current_batch.append(element)
        if len(self._current_batch) >= self.batch_size:
            self._process_batch(*args, **kwargs)
    
    def finalize(self, *args, **kwargs) -> List[Any]:
        """
        Process any remaining elements in the current batch
        
        Args:
            *args: Additional arguments to pass to process_batch
            **kwargs: Additional keyword arguments to pass to process_batch
            
        Returns:
            List of results from all processed batches
        """
        if self._current_batch:
            self._process_batch(*args, **kwargs)
        return self._results
    
    def _process_batch(self, *args, **kwargs) -> None:
        """
        Process the current batch of elements
        
        Args:
            *args: Additional arguments to pass to process_batch
            **kwargs: Additional keyword arguments to pass to process_batch
        """
        if not self._current_batch:
            return
            
        try:
            batch_results = self.process_batch(self._current_batch, *args, **kwargs)
            if batch_results is not None:
                if isinstance(batch_results, (list, tuple)):
                    self._results.extend(batch_results)
                else:
                    self._results.append(batch_results)
        except Exception as e:
            self.logger.error(f"Error processing batch: {e}", exc_info=True)
            raise
        finally:
            self._current_batch = []
    
    @abstractmethod
    def process_batch(self, batch: List[T], *args, **kwargs) -> Any:
        """
        Process a batch of elements
        
        Args:
            batch: List of elements to process
            *args: Additional arguments
            **kwargs: Additional keyword arguments
            
        Returns:
            Result of processing the batch, which will be added to the results list.
            Can be a single value or a sequence of values.
        """
        pass


class DocumentBatchVisitor(BatchSetVisitor[Dict[str, Any]]):
    """
    Visitor that processes documents in batches.
    
    This is a concrete implementation of BatchSetVisitor specifically for
    processing document dictionaries.
    """
    
    def __init__(self, batch_size: int = 32, text_key: str = 'text'):
        """
        Initialize the document batch visitor
        
        Args:
            batch_size: Number of documents to process in each batch
            text_key: Key in the document dictionary containing the text content
        """
        super().__init__(batch_size)
        self.text_key = text_key
    
    def process_batch(self, batch: List[Dict[str, Any]], *args, **kwargs) -> List[Dict[str, Any]]:
        """
        Process a batch of documents
        
        Args:
            batch: List of document dictionaries
            *args: Additional arguments
            **kwargs: Additional keyword arguments
            
        Returns:
            List of processed documents
        """
        # This is a template method that should be overridden by subclasses
        # to implement specific batch processing logic
        return batch


# Example usage:
if __name__ == "__main__":
    # Example of a simple batch processor that counts words in documents
    class WordCountVisitor(DocumentBatchVisitor):
        def process_batch(self, batch: List[Dict[str, Any]], *args, **kwargs) -> List[Dict[str, Any]]:
            processed = []
            for doc in batch:
                word_count = len(doc.get(self.text_key, '').split())
                processed.append({
                    'id': doc.get('id', ''),
                    'word_count': word_count
                })
            return processed
    
    # Example usage
    documents = [
        {'id': 'doc1', 'text': 'This is a test document'},
        {'id': 'doc2', 'text': 'Another test document with more words'},
        # ... more documents
    ]
    
    visitor = WordCountVisitor(batch_size=2)
    for doc in documents:
        visitor.visit(doc)
    
    results = visitor.finalize()
    print(f"Word counts: {results}")


# Export the public API
__all__ = ['Visitor', 'BatchSetVisitor', 'DocumentBatchVisitor']
