"""
Utility module for Newsies Analyzer.

This module provides various utility functions used throughout the Newsies Analyzer package.
"""

# Import key components to make them available at the package level
from .text_processing import preprocess_text  # noqa: F401
from .language import detect_language  # noqa: F401
from .filtering import filter_content  # noqa: F401

__all__ = [
    'preprocess_text',
    'detect_language',
    'filter_content'
]
