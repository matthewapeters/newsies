"""
newsies_trainer.llm.batch
Batch processing utilities for LLM training
"""
from typing import List, Dict, Any, Optional, Generator, Union, Tuple
import random
import numpy as np
from dataclasses import dataclass


@dataclass
class BatchSet:
    """
    A container for batching data for LLM training.
    
    This class handles batching of input data with support for shuffling,
    batching, and iteration over batches.
    """
    data: List[Dict[str, Any]]
    batch_size: int = 32
    shuffle: bool = True
    drop_last: bool = False
    
    def __post_init__(self):
        """Initialize the batch set"""
        self._n_samples = len(self.data)
        self._indices = list(range(self._n_samples))
        self._current_idx = 0
        
        if self.shuffle:
            random.shuffle(self._indices)
    
    def __len__(self) -> int:
        """Number of batches in the dataset"""
        if self.drop_last:
            return self._n_samples // self.batch_size
        return (self._n_samples + self.batch_size - 1) // self.batch_size
    
    def __iter__(self) -> 'BatchSet':
        """Reset the iterator and return self"""
        self._current_idx = 0
        if self.shuffle:
            random.shuffle(self._indices)
        return self
    
    def __next__(self) -> List[Dict[str, Any]]:
        """Get the next batch of data"""
        if self._current_idx >= self._n_samples:
            if self.drop_last or self._current_idx == 0:
                raise StopIteration
            # Return the last partial batch
            batch_indices = self._indices[self._current_idx:]
            self._current_idx = self._n_samples
            return [self.data[i] for i in batch_indices]
        
        end_idx = min(self._current_idx + self.batch_size, self._n_samples)
        batch_indices = self._indices[self._current_idx:end_idx]
        self._current_idx = end_idx
        
        return [self.data[i] for i in batch_indices]
    
    def get_batch(self, index: int) -> List[Dict[str, Any]]:
        """
        Get a specific batch by index
        
        Args:
            index: Batch index
            
        Returns:
            List of data items in the batch
            
        Raises:
            IndexError: If index is out of bounds
        """
        if index >= len(self):
            raise IndexError(f"Batch index {index} out of range (0, {len(self) - 1})")
            
        start_idx = index * self.batch_size
        end_idx = start_idx + self.batch_size
        
        if end_idx > self._n_samples and not self.drop_last:
            end_idx = self._n_samples
        
        batch_indices = self._indices[start_idx:end_idx]
        return [self.data[i] for i in batch_indices]
    
    def split(self, ratio: float = 0.8, shuffle: bool = True) -> Tuple['BatchSet', 'BatchSet']:
        """
        Split the dataset into two parts
        
        Args:
            ratio: Ratio of data for the first set (0-1)
            shuffle: Whether to shuffle before splitting
            
        Returns:
            Tuple of (train_set, val_set)
        """
        if shuffle:
            indices = random.sample(range(len(self.data)), len(self.data))
        else:
            indices = list(range(len(self.data)))
            
        split_idx = int(len(indices) * ratio)
        train_indices = indices[:split_idx]
        val_indices = indices[split_idx:]
        
        train_data = [self.data[i] for i in train_indices]
        val_data = [self.data[i] for i in val_indices]
        
        return (
            BatchSet(train_data, self.batch_size, self.shuffle, self.drop_last),
            BatchSet(val_data, self.batch_size, self.shuffle, self.drop_last)
        )


class BatchRetriever:
    """
    Helper class for retrieving batches of data with various sampling strategies
    """
    def __init__(self, data: List[Dict[str, Any]], batch_size: int = 32):
        """
        Initialize the batch retriever
        
        Args:
            data: List of data items
            batch_size: Size of each batch
        """
        self.data = data
        self.batch_size = batch_size
        self._n_samples = len(data)
    
    def sequential_batches(self) -> Generator[List[Dict[str, Any]], None, None]:
        """Generate batches sequentially"""
        for i in range(0, len(self.data), self.batch_size):
            yield self.data[i:i + self.batch_size]
    
    def random_batches(self) -> Generator[List[Dict[str, Any]], None, None]:
        """Generate batches in random order"""
        indices = list(range(len(self.data)))
        random.shuffle(indices)
        
        for i in range(0, len(indices), self.batch_size):
            batch_indices = indices[i:i + self.batch_size]
            yield [self.data[idx] for idx in batch_indices]
    
    def stratified_batches(self, 
                          label_key: str, 
                          n_buckets: int = 10) -> Generator[List[Dict[str, Any]], None, None]:
        """
        Generate batches with stratified sampling
        
        Args:
            label_key: Key in data items containing the label
            n_buckets: Number of buckets to use for stratification
            
        Yields:
            Batches of data with similar label distribution
        """
        # Group data by label
        label_to_indices = {}
        for i, item in enumerate(self.data):
            label = str(item.get(label_key, ''))
            if label not in label_to_indices:
                label_to_indices[label] = []
            label_to_indices[label].append(i)
        
        # Create buckets with balanced label distribution
        buckets = [[] for _ in range(n_buckets)]
        for label, indices in label_to_indices.items():
            random.shuffle(indices)
            bucket_idx = 0
            for idx in indices:
                buckets[bucket_idx].append(idx)
                bucket_idx = (bucket_idx + 1) % n_buckets
        
        # Flatten buckets and shuffle within each bucket
        all_indices = []
        for bucket in buckets:
            random.shuffle(bucket)
            all_indices.extend(bucket)
        
        # Yield batches
        for i in range(0, len(all_indices), self.batch_size):
            batch_indices = all_indices[i:i + self.batch_size]
            yield [self.data[idx] for idx in batch_indices]


# Export the public API
__all__ = ['BatchSet', 'BatchRetriever']
