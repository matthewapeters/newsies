"""
newsies.chromadb_client
"""

# Import only what's actually used - others available for explicit import
from newsies_clients.chromadb_client.main import ChromaDBClient
from newsies_clients.chromadb_client.ordinal_references import find_ordinal
from newsies_clients.chromadb_client.collections import collections
from newsies_clients.chromadb_client.headlines import get_all_headlines

__all__ = [
    'ChromaDBClient',
    'find_ordinal',
    'collections',
    'get_all_headlines'
]
