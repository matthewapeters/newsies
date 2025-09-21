"""
N-gram analysis module for Newsies Analyzer.

This module provides functionality for extracting and analyzing n-grams from text.
"""

def extract_ngrams(text, n=2):
    """
    Extract n-grams from the given text.
    
    Args:
        text (str): The input text to analyze.
        n (int): The size of the n-grams to extract (default: 2 for bigrams).
        
    Returns:
        list: A list of n-grams.
    """
    if not text or not isinstance(text, str):
        return []
        
    # Tokenize the text into words
    words = text.split()
    
    # Generate n-grams using list comprehension
    ngrams = [' '.join(words[i:i+n]) for i in range(len(words)-n+1)]
    
    return ngrams

def analyze_ngram_frequency(texts, n=2):
    """
    Analyze the frequency of n-grams in a list of texts.
    
    Args:
        texts (list): List of input texts to analyze.
        n (int): The size of the n-grams to analyze (default: 2 for bigrams).
        
    Returns:
        dict: A dictionary mapping n-grams to their frequencies.
    """
    if not texts or not isinstance(texts, (list, tuple)):
        return {}
        
    frequency = {}
    
    for text in texts:
        if not isinstance(text, str):
            continue
            
        # Extract n-grams from the text
        ngrams = extract_ngrams(text, n)
        
        # Update frequency counts
        for ngram in ngrams:
            frequency[ngram] = frequency.get(ngram, 0) + 1
    
    return frequency
