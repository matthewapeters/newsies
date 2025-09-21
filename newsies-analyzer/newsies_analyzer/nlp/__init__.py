"""
Natural Language Processing module for Newsies Analyzer.

This module provides NLP functionality including named entity recognition,
ngram analysis, and text embeddings.
"""

# Import key components to make them available at the package level
from .ner import extract_named_entities, filter_entities_by_type  # noqa: F401
from .ngrams import extract_ngrams, analyze_ngram_frequency  # noqa: F401
from .embeddings import generate_embeddings, calculate_similarity, generate_batch_embeddings  # noqa: F401

__all__ = [
    'extract_named_entities',
    'filter_entities_by_type',
    'extract_ngrams',
    'analyze_ngram_frequency',
    'generate_embeddings',
    'calculate_similarity',
    'generate_batch_embeddings'
]
