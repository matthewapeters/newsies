"""
Text summarization module for Newsies Analyzer.

This module provides functionality for generating summaries from text content.
"""

# This is a placeholder that can be patched in tests
pipeline = None

def summarize_text(text, max_length=150):
    """
    Generate a summary of the input text.
    
    Args:
        text (str): The input text to summarize.
        max_length (int): Maximum length of the summary in characters.
        
    Returns:
        str: The generated summary.
    """
    if not text or not isinstance(text, str):
        return ""
    
    # Use pipeline if available (for testing/mocking)
    if pipeline is not None:
        try:
            result = pipeline(text, max_length=max_length, min_length=30, do_sample=False)
            if isinstance(result, list) and len(result) > 0:
                return result[0].get('summary_text', '')
        except Exception:
            pass  # Fall back to simple implementation
    
    # Simple fallback implementation
    sentences = text.split('. ')
    summary = sentences[0] if sentences else text
    
    # Truncate if needed
    if len(summary) > max_length:
        summary = summary[:max_length].rsplit(' ', 1)[0] + '...'
    
    return summary

def summarize_batch(articles, max_length=150):
    """
    Generate summaries for a batch of articles.
    
    Args:
        articles (list): List of article dictionaries with 'content' key.
        max_length (int): Maximum length of each summary in characters.
        
    Returns:
        list: List of dictionaries with 'summary' added to each article.
    """
    if not articles or not isinstance(articles, list):
        return []
    
    result = []
    for article in articles:
        if not isinstance(article, dict):
            continue
            
        content = article.get('content', '')
        summary = summarize_text(content, max_length)
        
        article_copy = article.copy()
        article_copy['summary'] = summary
        result.append(article_copy)
    
    return result
