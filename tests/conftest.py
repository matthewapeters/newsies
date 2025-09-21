"""
Global test configuration and fixtures for Newsies test suite
"""

import os
import sys
import pytest
from unittest.mock import patch, MagicMock, mock_open, PropertyMock
from datetime import datetime, timedelta
import json
from pathlib import Path

# Mock ChromaDB before any imports
import chromadb
from chromadb.config import Settings

# Create a mock ChromaDB client
class MockChromaClient:
    def __init__(self, *args, **kwargs):
        self._collections = {}
        # Handle both direct Settings object and kwargs
        if 'settings' in kwargs:
            if isinstance(kwargs['settings'], Settings):
                self._settings = kwargs['settings']
            else:
                self._settings = Settings(**kwargs['settings'])
        else:
            self._settings = Settings()
        
    def get_or_create_collection(self, name, **kwargs):
        if name not in self._collections:
            self._collections[name] = MockCollection(name)
        return self._collections[name]
        
    def get_collection(self, name, **kwargs):
        if name not in self._collections:
            raise ValueError(f"Collection {name} not found")
        return self._collections[name]
        
    def list_collections(self):
        return list(self._collections.values())
        
    def delete_collection(self, name):
        if name in self._collections:
            del self._collections[name]
            return True
        return False
        
    def reset(self):
        self._collections.clear()
        return True

class MockCollection:
    def __init__(self, name):
        self.name = name
        self._documents = {}
        self._embeddings = {}
        self._metadatas = {}
        
    def add(self, ids, embeddings=None, metadatas=None, documents=None):
        if not isinstance(ids, list):
            ids = [ids]
            if embeddings is not None:
                embeddings = [embeddings]
            if metadatas is not None:
                metadatas = [metadatas]
            if documents is not None:
                documents = [documents]
                
        for i, doc_id in enumerate(ids):
            self._documents[doc_id] = documents[i] if documents and i < len(documents) else None
            if embeddings and i < len(embeddings):
                self._embeddings[doc_id] = embeddings[i]
            if metadatas and i < len(metadatas):
                self._metadatas[doc_id] = metadatas[i]
    
    def get(self, ids=None, where=None, where_document=None, include=None):
        if ids is None:
            ids = list(self._documents.keys())
        
        result = {"ids": [], "documents": [], "metadatas": [], "embeddings": []}
        for doc_id in ids:
            if doc_id in self._documents:
                result["ids"].append(doc_id)
                result["documents"].append(self._documents[doc_id])
                result["metadatas"].append(self._metadatas.get(doc_id, {}))
                result["embeddings"].append(self._embeddings.get(doc_id, None))
        return result
    
    def query(self, query_embeddings=None, where=None, where_document=None, n_results=10, include=None):
        # Simple mock implementation - just return the first n_results documents
        ids = list(self._documents.keys())[:n_results]
        return self.get(ids=ids)
    
    def upsert(self, ids, embeddings=None, metadatas=None, documents=None):
        self.add(ids, embeddings, metadatas, documents)
    
    def delete(self, ids=None, where=None, where_document=None):
        if ids is not None:
            for doc_id in ids:
                if doc_id in self._documents:
                    del self._documents[doc_id]
                    if doc_id in self._embeddings:
                        del self._embeddings[doc_id]
                    if doc_id in self._metadatas:
                        del self._metadatas[doc_id]
                        
    def count(self):
        """Return the number of documents in the collection."""
        return len(self._documents)

# Patch the ChromaDB client before any imports
chromadb.HttpClient = MockChromaClient
chromadb.PersistentClient = MockChromaClient
chromadb.Client = MockChromaClient

# Add the project root to the Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "newsies-common"))
sys.path.insert(0, str(project_root / "newsies-api"))
sys.path.insert(0, str(project_root / "newsies-scraper"))
sys.path.insert(0, str(project_root / "newsies-analyzer"))
sys.path.insert(0, str(project_root / "newsies-trainer"))
sys.path.insert(0, str(project_root / "newsies-cli"))
sys.path.insert(0, str(project_root / "newsies-clients"))


@pytest.fixture(scope="session", autouse=True)
def setup_test_environment():
    """Set up test environment with required configuration"""
    # Mock environment variables with comprehensive defaults
    test_env = {
        # ChromaDB configuration
        'CHROMADB_HOST': 'localhost',
        'CHROMADB_PORT': '8000',
        'CHROMADB_USER': 'test_user',
        'CHROMADB_CREDS': 'test_user:test_password',
        'CHROMA_SERVER_AUTH_CREDENTIALS': 'test_user:test_password',
        'CHROMA_SERVER_AUTH_CREDENTIALS_PROVIDER': 'chromadb.auth.token_auth.TokenAuthServerProvider',
        'CHROMA_SERVER_AUTH_PROVIDER': 'chromadb.auth.token_auth.TokenAuthServerProvider',
        'CHROMA_SERVER_AUTH_CREDENTIALS_FILE': None,
        'CHROMA_SERVER_AUTH_CREDENTIALS_PROVIDER_FILE': None,
        'CHROMA_SERVER_AUTH_PROVIDER_FILE': None,
        'CHROMA_CLIENT_AUTH_CREDENTIALS': 'test_user:test_password',
        'CHROMA_CLIENT_AUTH_CREDENTIALS_PROVIDER': 'chromadb.auth.token_auth.TokenAuthClientProvider',
        'CHROMA_CLIENT_AUTH_PROVIDER': 'chromadb.auth.token_auth.TokenAuthClientProvider',
        'CHROMA_CLIENT_AUTH_CREDENTIALS_FILE': None,
        'CHROMA_CLIENT_AUTH_CREDENTIALS_PROVIDER_FILE': None,
        'CHROMA_CLIENT_AUTH_PROVIDER_FILE': None,
        
        # Redis configuration
        'REDIS_HOST': 'localhost',
        'REDIS_PORT': '6379',
        'REDIS_USER': 'test_user',
        'REDIS_CREDS': 'test_user:test_password',
        'REDIS_URL': 'redis://test_user:test_password@localhost:6379/0',
        
        # Application configuration
        'MODEL_CACHE_DIR': '/tmp/test_models',
        'TRAINING_DATA_DIR': '/tmp/test_data',
        'LOG_LEVEL': 'INFO',
        'ENVIRONMENT': 'test',
        
        # Performance tuning
        'TOKENIZERS_PARALLELISM': 'false',
        'PYTORCH_CUDA_ALLOC_CONF': 'max_split_size_mb:128',
        'OMP_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '1',
        'NUMEXPR_NUM_THREADS': '1',
        'OPENBLAS_NUM_THREADS': '1',
        'VECLIB_MAXIMUM_THREADS': '1',
        
        # Feature flags
        'ENABLE_ANALYTICS': 'false',
        'ENABLE_TELEMETRY': 'false',
        'ENABLE_UPDATE_CHECKS': 'false'
    }
    
    # Set environment variables, skipping None values
    for key, value in test_env.items():
        if value is not None:
            os.environ[key] = str(value)
    
    yield
    
    # Cleanup environment variables
    for key in test_env.keys():
        os.environ.pop(key, None)


@pytest.fixture(scope="session")
def mock_redis_connection():
    """Mock Redis connection for all tests with comprehensive method coverage"""
    with patch('redis.Redis') as mock_redis:
        # Create a mock Redis instance with common methods
        mock_instance = Mock()
        
        # Basic operations
        mock_instance.ping.return_value = True
        mock_instance.set.return_value = True
        mock_instance.setex.return_value = True
        mock_instance.get.return_value = b'test_value'
        mock_instance.mget.return_value = [b'test_value1', b'test_value2']
        mock_instance.delete.return_value = 1
        mock_instance.exists.return_value = True
        mock_instance.incr.return_value = 1
        mock_instance.decr.return_value = 0
        
        # Hash operations
        mock_instance.hset.return_value = 1
        mock_instance.hget.return_value = b'hash_value'
        mock_instance.hgetall.return_value = {b'key1': b'value1', b'key2': b'value2'}
        mock_instance.hdel.return_value = 1
        
        # Set operations
        mock_instance.sadd.return_value = 1
        mock_instance.smembers.return_value = {b'member1', b'member2'}
        mock_instance.sismember.return_value = True
        
        # List operations
        mock_instance.lpush.return_value = 1
        mock_instance.rpush.return_value = 1
        mock_instance.lrange.return_value = [b'item1', b'item2']
        mock_instance.lpop.return_value = b'popped_item'
        mock_instance.rpop.return_value = b'popped_item'
        
        # Pub/sub
        mock_instance.publish.return_value = 1
        
        # Pipeline
        pipeline_mock = Mock()
        pipeline_mock.__enter__.return_value = pipeline_mock
        pipeline_mock.execute.return_value = [True, b'test_value', 1]
        mock_instance.pipeline.return_value = pipeline_mock
        
        mock_redis.return_value = mock_instance
        yield mock_instance


@pytest.fixture(scope="session")
def mock_chromadb_client():
    """Enhanced mock ChromaDB client with comprehensive test coverage"""
    class MockCollection:
        def __init__(self, name="test_collection"):
            self.name = name
            self.data = {
                'ids': [],
                'documents': [],
                'metadatas': [],
                'embeddings': []
            }
            
        def add(self, ids=None, embeddings=None, metadatas=None, documents=None):
            if ids is not None:
                self.data['ids'].extend(ids)
            if documents is not None:
                self.data['documents'].extend(documents)
            if metadatas is not None:
                self.data['metadatas'].extend(metadatas)
            if embeddings is not None:
                self.data['embeddings'].extend(embeddings)
            return True
            
        def count(self):
            return len(self.data['ids'])
            
        def get(self, ids=None, where=None, where_document=None, include=None):
            # Simple implementation - in a real test, you'd filter based on the parameters
            return self.data
            
        def query(self, query_embeddings=None, n_results=10, where=None, where_document=None, include=None):
            # Return mock query results
            return {
                'ids': [self.data['ids'][:n_results]] if self.data['ids'] else [[]],
                'distances': [[0.1] * min(n_results, len(self.data.get('ids', [])))],
                'documents': [self.data['documents'][:n_results]] if self.data['documents'] else [[]],
                'metadatas': [self.data['metadatas'][:n_results]] if self.data['metadatas'] else [[]],
                'embeddings': [self.data['embeddings'][:n_results]] if self.data.get('embeddings') else None
            }
            
        def delete(self, ids=None, where=None, where_document=None):
            if ids:
                # Simple deletion by ID - in a real test, you'd implement proper filtering
                for id_to_remove in ids:
                    if id_to_remove in self.data['ids']:
                        idx = self.data['ids'].index(id_to_remove)
                        for key in self.data:
                            if isinstance(self.data[key], list) and len(self.data[key]) > idx:
                                self.data[key].pop(idx)
            return True
    
    class MockDatabase:
        def __init__(self):
            self.collections = {}
            
        def list_collections(self):
            return [Mock(name=name) for name in self.collections.keys()]
            
        def get_or_create_collection(self, name, **kwargs):
            if name not in self.collections:
                self.collections[name] = MockCollection(name)
            return self.collections[name]
            
        def get_collection(self, name, **kwargs):
            if name not in self.collections:
                raise ValueError(f"Collection {name} does not exist")
            return self.collections[name]
            
        def delete_collection(self, name):
            if name in self.collections:
                del self.collections[name]
                return True
            return False
    
    # Create a mock database instance
    mock_db = MockDatabase()
    
    # Create a test collection with some data
    test_collection = mock_db.get_or_create_collection("test_collection")
    test_collection.add(
        ids=["doc1", "doc2"],
        documents=["Test document 1", "Test document 2"],
        metadatas=[{"source": "test"}, {"source": "test"}],
        embeddings=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    )
    
    # Create a mock client class that will return our mock database
    class MockChromaClient:
        def __init__(self, **kwargs):
            # Store any connection parameters for verification
            self._connection_params = kwargs
            # Return our mock database for all client types
            self._db = mock_db
            
        def __getattr__(self, name):
            # Delegate all other attribute access to the mock database
            return getattr(self._db, name)
            
        def get_or_create_collection(self, name, **kwargs):
            return self._db.get_or_create_collection(name, **kwargs)
            
        def get_collection(self, name, **kwargs):
            return self._db.get_collection(name, **kwargs)
            
        def list_collections(self):
            return self._db.list_collections()
            
        def delete_collection(self, name):
            return self._db.delete_collection(name)
            
        def reset(self):
            # Clear all collections
            self._db.collections.clear()
            return True
    
    # Patch all ChromaDB client types to return our mock client
    with patch('chromadb.Client', MockChromaClient), \
         patch('chromadb.HttpClient', MockChromaClient), \
         patch('chromadb.PersistentClient', MockChromaClient), \
         patch('newsies_clients.chroma_client.chromadb.HttpClient', MockChromaClient), \
         patch('newsies_clients.chroma_client.chromadb.PersistentClient', MockChromaClient), \
         patch('newsies_clients.chroma_client.chromadb.Client', MockChromaClient):
        # Also patch the collection class directly
        with patch('chromadb.api.models.Collection.Collection', return_value=test_collection):
            # Also patch the CRMADB class in newsies_clients
            with patch('newsies_clients.chroma_client.CRMADB', return_value=test_collection):
                yield mock_db


@pytest.fixture
def mock_task_status():
    """Mock task status system for all tests"""
    with patch('newsies_common.redis_task_status.RedisTaskStatus') as mock:
        mock_instance = Mock()
        mock.return_value = mock_instance
        
        mock_instance.create_task.return_value = 'test_task_123'
        mock_instance.set_status.return_value = True
        mock_instance.get_status.return_value = 'running'
        mock_instance.complete_task.return_value = True
        mock_instance.fail_task.return_value = True
        
        yield mock_instance


@pytest.fixture
def sample_articles():
    """Sample articles for testing"""
    return [
        {
            'id': 'article_1',
            'title': 'AI Breakthrough in Healthcare',
            'content': 'Artificial intelligence has made significant strides in medical diagnosis.',
            'url': 'https://example.com/article1',
            'published_date': '2024-01-01T00:00:00Z',
            'summary': 'AI improves medical diagnosis accuracy.'
        },
        {
            'id': 'article_2',
            'title': 'Climate Change Impact',
            'content': 'Global warming continues to affect weather patterns worldwide.',
            'url': 'https://example.com/article2',
            'published_date': '2024-01-02T00:00:00Z',
            'summary': 'Climate change affects global weather patterns.'
        }
    ]


@pytest.fixture
def mock_model_components():
    """Mock ML model components for testing"""
    with patch('torch.cuda.is_available', return_value=False):
        with patch('transformers.AutoTokenizer') as mock_tokenizer:
            with patch('transformers.AutoModel') as mock_model:
                mock_tokenizer_instance = Mock()
                mock_model_instance = Mock()
                
                mock_tokenizer.from_pretrained.return_value = mock_tokenizer_instance
                mock_model.from_pretrained.return_value = mock_model_instance
                
                # Mock tokenizer methods
                mock_tokenizer_instance.encode.return_value = [1, 2, 3, 4, 5]
                mock_tokenizer_instance.decode.return_value = "decoded text"
                
                yield {
                    'tokenizer': mock_tokenizer_instance,
                    'model': mock_model_instance
                }


@pytest.fixture
def mock_external_apis():
    """Mock external API calls for testing"""
    with patch('requests.get') as mock_get:
        with patch('requests.post') as mock_post:
            # Mock successful API responses
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {'status': 'success', 'data': []}
            mock_response.text = 'Mock response text'
            
            mock_get.return_value = mock_response
            mock_post.return_value = mock_response
            
            yield {
                'get': mock_get,
                'post': mock_post,
                'response': mock_response
            }


# Configure pytest markers
def pytest_configure(config):
    """Configure custom pytest markers"""
    config.addinivalue_line(
        "markers", "unit: mark test as a unit test"
    )
    config.addinivalue_line(
        "markers", "integration: mark test as an integration test"
    )
    config.addinivalue_line(
        "markers", "gpu: mark test as requiring GPU"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )


# Skip GPU tests if CUDA not available
def pytest_collection_modifyitems(config, items):
    """Modify test collection to skip GPU tests when CUDA unavailable"""
    try:
        import torch
        cuda_available = torch.cuda.is_available()
    except ImportError:
        cuda_available = False
    
    if not cuda_available:
        skip_gpu = pytest.mark.skip(reason="CUDA not available")
        for item in items:
            if "gpu" in item.keywords:
                item.add_marker(skip_gpu)
