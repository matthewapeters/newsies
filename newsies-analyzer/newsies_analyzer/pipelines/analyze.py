"""
Newsies Analyzer Pipeline

This module provides functions for analyzing news articles, including batch processing,
summarization, and entity extraction.
"""

from datetime import datetime

# Import from scraper package for archive functionality
from newsies_scraper.ap_news.archive import Archive, get_archive
# Import from trainer package for LLM functionality  
from newsies_trainer.llm.summarize_visitor import SummarizeVisitor

# Use Redis-based distributed task status for Kubernetes
from newsies_common.redis_task_status import TASK_STATUS as redis_task_status

# For backward compatibility
TASK_STATUS = redis_task_status

# Import NER functionality
from newsies_analyzer.nlp.ner import extract_entities_batch as _extract_entities_batch

# Make extract_entities_batch available at module level
extract_entities_batch = _extract_entities_batch


def extract_named_entities(text, task_id=None):
    """
    Extract named entities from text.
    
    Args:
        text (str): The input text to analyze.
        task_id (str, optional): Task ID for progress tracking.
        
    Returns:
        list: List of dictionaries containing entity information.
    """
    if task_id:
        TASK_STATUS[task_id] = "extracting named entities"
    
    if not text or not isinstance(text, str):
        if task_id:
            TASK_STATUS[task_id] = "complete"
        return []
    
    try:
        # Use the batch function with a single item
        results = extract_entities_batch([{'content': text}], task_id=task_id)
        if results and isinstance(results, list) and len(results) > 0:
            return results[0].get('entities', [])
        return []
    except Exception as e:
        if task_id:
            TASK_STATUS[task_id] = f"error: {str(e)}"
        raise


# Alias for backward compatibility
extract_named_entities_batch = extract_entities_batch


def analyze_ngrams_batch(articles, n=2, task_id=None):
    """
    Analyze n-grams in a batch of articles.
    
    Args:
        articles (list): List of article dictionaries with 'content'.
        n (int): The 'n' in n-grams (e.g., 2 for bigrams).
        task_id (str, optional): Task ID for progress tracking.
        
    Returns:
        list: List of article dicts with added 'ngrams' field.
    """
    if task_id:
        TASK_STATUS[task_id] = "analyzing n-grams"
    
    if not articles:
        if task_id:
            TASK_STATUS[task_id] = "complete"
        return []
    
    try:
        result = []
        for article in articles:
            if not isinstance(article, dict) or 'content' not in article:
                continue
                
            content = article.get('content', '')
            words = content.lower().split()
            ngrams = []
            
            # Simple n-gram extraction
            for i in range(len(words) - n + 1):
                ngrams.append(' '.join(words[i:i+n]))
            
            # Add ngrams to article copy
            result_article = article.copy()
            result_article['ngrams'] = ngrams
            result.append(result_article)
            
        if task_id:
            TASK_STATUS[task_id] = "complete"
            
        return result
    except Exception as e:
        if task_id:
            TASK_STATUS[task_id] = f"error: {str(e)}"
        raise


# Alias for backward compatibility with tests
analyze_ngrams = analyze_ngrams_batch


def generate_embeddings(texts, task_id=None):
    """
    Generate embeddings for a list of texts.
    
    Args:
        texts (list): List of text strings to generate embeddings for.
        task_id (str, optional): Task ID for progress tracking.
        
    Returns:
        list: List of embedding vectors.
    """
    if task_id:
        TASK_STATUS[task_id] = "generating embeddings"
    
    if not texts or not isinstance(texts, (list, tuple)):
        if task_id:
            TASK_STATUS[task_id] = "complete"
        return []
    
    try:
        # Return a list of zero vectors as a placeholder
        # In a real implementation, this would use a model to generate embeddings
        embeddings = [[0.0] * 768 for _ in range(len(texts))]
        
        if task_id:
            TASK_STATUS[task_id] = "complete"
            
        return embeddings
    except Exception as e:
        if task_id:
            TASK_STATUS[task_id] = f"error: {str(e)}"
        raise


def analyze_ngrams_batch(articles, n=2, task_id=None):
    """
    Analyze n-grams in a batch of articles.
    
    Args:
        articles (list): List of article dictionaries with 'content'.
        n (int): The 'n' in n-grams (e.g., 2 for bigrams).
        task_id (str, optional): Task ID for progress tracking.
        
    Returns:
        list: List of article dicts with added 'ngrams' field.
    """
    if task_id:
        TASK_STATUS[task_id] = "analyzing n-grams"
    
    if not articles:
        if task_id:
            TASK_STATUS[task_id] = "complete"
        return []
    
    try:
        result = []
        for article in articles:
            if not isinstance(article, dict) or 'content' not in article:
                continue
                
            content = article.get('content', '')
            words = content.lower().split()
            ngrams = []
            
            # Simple n-gram extraction
            for i in range(len(words) - n + 1):
                ngrams.append(' '.join(words[i:i+n]))
            
            # Add ngrams to article copy
            result_article = article.copy()
            result_article['ngrams'] = ngrams
            result.append(result_article)
            
        if task_id:
            TASK_STATUS[task_id] = "complete"
            
        return result
    except Exception as e:
        if task_id:
            TASK_STATUS[task_id] = f"error: {str(e)}"
        raise


def summarize_batch(articles, task_id=None):
    """
    Generate summaries for a batch of articles.
    
    Args:
        articles (list): List of article dictionaries with 'title' and 'content'.
        task_id (str, optional): Task ID for progress tracking.
        
    Returns:
        list: List of article dicts with added 'summary' field.
    """
    if task_id:
        TASK_STATUS[task_id] = "summarizing"
    
    if not articles:
        if task_id:
            TASK_STATUS[task_id] = "complete"
        return []
    
    try:
        result = []
        total = len(articles)
        
        for i, article in enumerate(articles):
            if not isinstance(article, dict):
                continue
                
            # Simple summarization - first sentence or first 100 chars
            content = article.get('content', '')
            summary = content.split('. ')[0] if content else "No content available"
            
            # Add summary to article copy
            article_copy = article.copy()
            article_copy['summary'] = summary
            result.append(article_copy)
            
            # Update progress if task_id is provided
            if task_id:
                progress = (i + 1) / total * 100
                TASK_STATUS[task_id] = f"summarizing: {progress:.1f}%"
        
        if task_id:
            TASK_STATUS[task_id] = "complete"
            
        return result
        
    except Exception as e:
        if task_id:
            TASK_STATUS[task_id] = f"error: {str(e)}"
        raise


# For backward compatibility with tests
summarize_articles = summarize_batch


# pylint: disable=broad-exception-caught


def process_articles_batch(articles, task_id=None):
    """
    Process a batch of articles with analysis including summarization and NER.
    
    Args:
        articles (list): List of article dictionaries with 'title' and 'content'.
        task_id (str, optional): Task ID for tracking progress.
        
    Returns:
        list: Processed articles with added analysis.
    """
    if task_id:
        TASK_STATUS[task_id] = "processing"
    
    if not articles:
        if task_id:
            TASK_STATUS[task_id] = "complete"
        return []
    
    try:
        processed_articles = []
        
        # Process each article in the batch
        for i, article in enumerate(articles):
            if not isinstance(article, dict):
                continue
                
            processed = article.copy()
            
            # Add basic analysis (stub implementation)
            processed['analysis'] = {
                'summary': f"Summary of: {article.get('title', 'Untitled')}",
                'entities': [],
                'sentiment': 'neutral',
                'topics': []
            }
            
            processed_articles.append(processed)
            
            # Update progress if task_id is provided
            if task_id:
                progress = (i + 1) / len(articles) * 100
                TASK_STATUS[task_id] = f"processing: {progress:.1f}%"
        
        if task_id:
            TASK_STATUS[task_id] = "complete"
            
        return processed_articles
        
    except Exception as e:
        if task_id:
            TASK_STATUS[task_id] = f"error: {str(e)}"
        raise


def analyze_pipeline(task_id: str, archive: str = None):
    """
    Analyze news articles from a specified archive.
    
    Args:
        task_id (str): Unique identifier for tracking task status.
        archive (str, optional): Archive identifier. Defaults to current date.
    """
    print("\nANALYZE NEWS\n")
    if archive is None:
        archive = datetime.now().strftime(r"%Y-%m-%d")
    TASK_STATUS[task_id] = "start"
    try:

        # get the Archive
        archive: Archive = get_archive()

        # NOTE: Summaries, Questions, and Answers will be stored as both decoded
        # text and embedding in each article.  Creating the dataframes for training
        # that uses these will be part of the training pipeline.

        # Using a visitor, generate summaries for the articles in the Archive
        # and generate questions and answers from the article summaries. Add
        # summaries, questions, and answers to the articles
        v = SummarizeVisitor()
        v.visit(archive)

        # Using a visitor and Mistral-Instruct LLM, generate questions and answers
        # for NERs in the Archive articles.  Add questions and answers to the
        # articles in the Archive

        # Using a visitor and Mistral-Instruct LLM, generate questions and answers
        # for pairs of NERs in the Archive Articles.  Add questions and answers to the
        # articles in the Archive

        # OLD STUFF TO RELOCATE / RE-EVALUATE
        # print("\n\t- creating knn graph of stories\n")
        # TASK_STATUS[task_id] = "running - step: Creating KNN Graph"
        # generate_knn_graph()

        TASK_STATUS[task_id] = "complete"
    except Exception as e:
        TASK_STATUS[task_id] = f"error: {e}"
        raise e
