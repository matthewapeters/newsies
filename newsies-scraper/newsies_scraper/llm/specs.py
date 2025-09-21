"""
newsies_scraper.llm.specs

Configuration and specifications for the scraper's LLM components.
"""

# Article formatting constants used by ArticleFormatVisitor
TITLE_START = "<title>"
TITLE_END = "</title>"
SECTION_START = "<section>"
SECTION_END = "</section>"
ITEM_ID_START = "<item_id>"
ITEM_ID_END = "</item_id>"
ARTICLE_START = "<article>"
ARTICLE_END = "</article>"
PUBDATE_START = "<pubdate>"
PUBDATE_END = "</pubdate>"
AUTHOR_START = "<author>"
AUTHOR_END = "</author>"

# Default model parameters
DEFAULT_MODEL_NAME = "gpt-4"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 2000

# API configuration
DEFAULT_API_TIMEOUT = 30  # seconds
MAX_RETRIES = 3
RETRY_DELAY = 2  # seconds

# Rate limiting
RATE_LIMIT_REQUESTS = 20  # max requests per minute
RATE_LIMIT_PERIOD = 60  # seconds

# Default prompt templates
DEFAULT_PROMPT_TEMPLATE = """
You are a helpful assistant that processes news articles. 
Please analyze the following article and extract the key information.

Article:
{article_text}

Please provide a concise summary and identify the main entities mentioned.
"""

# Error messages
ERROR_MSGS = {
    'api_error': "Error calling the LLM API: {error}",
    'rate_limit': "Rate limit exceeded. Please wait before making more requests.",
    'timeout': "Request to LLM API timed out after {timeout} seconds.",
    'invalid_response': "Received an invalid response from the LLM API.",
}

# Model-specific configurations
MODEL_CONFIGS = {
    "gpt-4": {
        "max_tokens": 8000,
        "temperature_range": (0.0, 1.0),
    },
    "gpt-3.5-turbo": {
        "max_tokens": 4000,
        "temperature_range": (0.0, 1.0),
    },
    "claude-2": {
        "max_tokens": 100000,
        "temperature_range": (0.0, 1.0),
    },
}

def get_model_config(model_name: str) -> dict:
    """
    Get configuration for a specific model.
    
    Args:
        model_name: Name of the model to get configuration for
        
    Returns:
        dict: Configuration for the specified model, or default if not found
    """
    return MODEL_CONFIGS.get(model_name, {
        "max_tokens": DEFAULT_MAX_TOKENS,
        "temperature_range": (0.0, 2.0),
    })
