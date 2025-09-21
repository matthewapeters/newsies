"""
Named Entity Recognition (NER) module for Newsies Analyzer.

This module provides functionality for extracting and filtering named entities from text.
"""

# This is a placeholder that can be patched in tests
nlp = None

def extract_entities(text):
    """
    Extract named entities from the given text.
    
    This function uses a spaCy-like interface when available, falling back to
    a simple regex-based implementation if nlp is not available.
    
    Args:
        text (str): The input text to analyze.
        
    Returns:
        list: A list of dictionaries containing entity information.
    """
    if not text or not isinstance(text, str):
        return []
    
    # Use spaCy-like interface if available (for testing/mocking)
    if nlp is not None:
        try:
            doc = nlp(text)
            return [
                {
                    'text': ent.text,
                    'start': ent.start_char,
                    'end': ent.end_char,
                    'label': ent.label_
                }
                for ent in doc.ents
            ]
        except Exception:
            pass  # Fall back to simple implementation
    
    # Simple regex-based fallback implementation
    import re
    
    # Common patterns for different entity types
    patterns = {
        'PERSON': r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',
        'ORG': r'\b(?:[A-Z][a-z]*\s+)*(?:Inc|Ltd|LLC|Corp|Company|Corporation|Group)\b',
        'GPE': r'\b(?:New York|London|Paris|Tokyo|Beijing|Washington|California|Texas|Japan|China|USA|UK|France|Germany)\b',
        'DATE': r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b',
    }
    
    entities = []
    
    for label, pattern in patterns.items():
        for match in re.finditer(pattern, text):
            entities.append({
                'text': match.group(0),
                'start': match.start(),
                'end': match.end(),
                'label': label
            })
    
    return entities

def extract_named_entities(text):
    """
    Alias for extract_entities for backward compatibility.
    """
    return extract_entities(text)

def filter_entities_by_type(entities, entity_types):
    """
    Filter entities by their type.
    
    Args:
        entities (list): List of entity dictionaries.
        entity_types (str or list): Single entity type or list of entity types to include.
        
    Returns:
        list: Filtered list of entities.
    """
    if not entities:
        return []
        
    # Convert single entity type to list for uniform handling
    if isinstance(entity_types, str):
        entity_types = [entity_types]
        
    # Filter entities by type
    return [entity for entity in entities if entity.get('label') in entity_types]


def extract_entities_batch(texts, entity_types=None, progress_callback=None):
    """
    Extract entities from a batch of texts.
    
    Args:
        texts (list): List of input texts to process.
        entity_types (list, optional): List of entity types to include. If None, all types are included.
        progress_callback (callable, optional): Optional callback function for progress updates.
        
    Returns:
        list: List of lists of entity dictionaries, one list per input text.
    """
    if not texts or not isinstance(texts, (list, tuple)):
        return []
        
    results = []
    total = len(texts)
    
    for i, text in enumerate(texts):
        if not text or not isinstance(text, str):
            results.append([])
            continue
            
        # Extract entities
        entities = extract_entities(text)
        
        # Filter by type if specified
        if entity_types:
            entities = filter_entities_by_type(entities, entity_types)
            
        results.append(entities)
        
        # Call progress callback if provided
        if callable(progress_callback):
            progress = (i + 1) / total * 100
            progress_callback(progress)
    
    return results
