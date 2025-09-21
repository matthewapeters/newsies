"""
Language detection utilities for Newsies Analyzer.

This module provides functions for detecting and processing languages in text.
"""

def detect_language(text, default='en'):
    """
    Detect the language of the given text using simple heuristics.
    
    Args:
        text (str): The input text to analyze.
        default (str): The default language code to return if detection fails.
        
    Returns:
        str: The detected language code (e.g., 'en', 'es', 'fr').
    """
    if not text or not isinstance(text, str):
        return default
    
    # Simple language detection based on common words and characters
    text = text.lower()
    
    # Common Spanish words and characters
    spanish_indicators = [' el ', ' la ', ' los ', ' las ', ' que ', ' y ', ' en ', ' de ', ' del ', ' por ', ' con ', ' es ', ' no ', ' se ']
    spanish_chars = ['á', 'é', 'í', 'ó', 'ú', 'ü', 'ñ']
    
    # Check for Spanish
    spanish_score = sum(1 for word in spanish_indicators if word in text)
    spanish_score += sum(1 for char in spanish_chars if char in text)
    
    if spanish_score > 0:
        return 'es'
    
    # Common French words and characters
    french_indicators = [' le ', ' la ', ' les ', ' et ', ' est ', ' dans ', ' des ', ' qui ', ' que ']
    french_chars = ['é', 'è', 'ê', 'ë', 'à', 'â', 'ç', 'î', 'ï', 'ô', 'ù', 'û', 'ü']
    
    # Check for French
    french_score = sum(1 for word in french_indicators if word in text)
    french_score += sum(1 for char in french_chars if char in text)
    
    if french_score > 0:
        return 'fr'
    
    # Default to English if no strong indicators of other languages
    return default
