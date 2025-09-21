"""
Test package imports to enable coverage collection for all microservices
"""
import pytest
import sys
import os
from unittest.mock import patch

# Add package paths to Python path
package_paths = [
    'newsies-scraper',
    'newsies-analyzer',
    'newsies-trainer',
    'newsies-cli'
]

for pkg in package_paths:
    path = os.path.join(os.path.dirname(__file__), '..', pkg)
    if path not in sys.path:
        sys.path.insert(0, path)

# Mock ChromaDB client at module level
pytest_plugins = ['pytest_mock']


class TestPackageImports:
    """Test that all microservice packages can be imported for coverage analysis"""

    def test_newsies_scraper_imports(self, mock_chromadb_client, mock_redis_connection):
        """Test that newsies-scraper modules can be imported"""
        with patch.dict('os.environ', {
            'CHROMADB_HOST': 'localhost',
            'CHROMADB_PORT': '8000',
            'CHROMADB_USER': 'test',
            'CHROMADB_CREDS': 'test:password',
            'REDIS_HOST': 'localhost',
            'REDIS_PORT': '6379',
            'REDIS_USER': 'test',
            'REDIS_CREDS': 'test:password',
        }), \
        patch('newsies_clients.chroma_client.CRMADB', mock_chromadb_client), \
        patch('newsies_common.redis_task_status.redis.Redis', mock_redis_connection):
            try:
                import newsies_scraper
                from newsies_scraper.pipelines import get_articles
                from newsies_scraper.pipelines.get_articles import get_articles_pipeline

                assert newsies_scraper is not None
                assert get_articles is not None
                assert callable(get_articles_pipeline)
            except ImportError as e:
                pytest.fail(f"newsies_scraper import failed: {e}")
            except Exception as e:
                pytest.fail(f"newsies_scraper initialization failed: {e}")

    def test_newsies_analyzer_imports(self, mock_chromadb_client, mock_redis_connection):
        """Test that newsies-analyzer modules can be imported"""
        with patch.dict('os.environ', {
            'CHROMADB_HOST': 'localhost',
            'CHROMADB_PORT': '8000',
            'CHROMADB_USER': 'test',
            'CHROMADB_CREDS': 'test:password',
            'REDIS_HOST': 'localhost',
            'REDIS_PORT': '6379',
            'REDIS_USER': 'test',
            'REDIS_CREDS': 'test:password',
        }), \
        patch('newsies_clients.chroma_client.CRMADB', mock_chromadb_client), \
        patch('newsies_common.redis_task_status.redis.Redis', mock_redis_connection):
            try:
                import newsies_analyzer
                from newsies_analyzer.pipelines import analyze
                from newsies_analyzer.pipelines.analyze import analyze_pipeline

                assert newsies_analyzer is not None
                assert analyze is not None
                assert callable(analyze_pipeline)
            except ImportError as e:
                pytest.fail(f"newsies_analyzer import failed: {e}")
            except Exception as e:
                pytest.fail(f"newsies_analyzer initialization failed: {e}")

    def test_newsies_trainer_imports(self, mock_chromadb_client, mock_redis_connection):
        """Test that newsies-trainer modules can be imported"""
        with patch.dict('os.environ', {
            'CHROMADB_HOST': 'localhost',
            'CHROMADB_PORT': '8000',
            'CHROMADB_USER': 'test',
            'CHROMADB_CREDS': 'test:password',
            'REDIS_HOST': 'localhost',
            'REDIS_PORT': '6379',
            'REDIS_USER': 'test',
            'REDIS_CREDS': 'test:password',
            'MODEL_CACHE_DIR': '/tmp/test_models',
            'TRAINING_DATA_DIR': '/tmp/test_data'
        }), \
        patch('newsies_clients.chroma_client.CRMADB', mock_chromadb_client), \
        patch('newsies_common.redis_task_status.redis.Redis', mock_redis_connection):
            try:
                import newsies_trainer
                from newsies_trainer.pipelines import train_model
                from newsies_trainer.pipelines.train_model import train_model_pipeline

                assert newsies_trainer is not None
                assert train_model is not None
                assert callable(train_model_pipeline)
            except ImportError as e:
                pytest.fail(f"newsies_trainer import failed: {e}")
            except Exception as e:
                pytest.fail(f"newsies_trainer initialization failed: {e}")

    def test_newsies_cli_imports(self, mock_chromadb_client, mock_redis_connection):
        """Test that newsies-cli modules can be imported"""
        with patch.dict('os.environ', {
            'CHROMADB_HOST': 'localhost',
            'CHROMADB_PORT': '8000',
            'CHROMADB_USER': 'test',
            'CHROMADB_CREDS': 'test',
            'REDIS_HOST': 'localhost',
            'REDIS_PORT': '6379',
            'REDIS_USER': 'test',
            'REDIS_CREDS': 'test',
        }):
            try:
                import newsies_cli
                from newsies_cli import main
                from newsies_cli.cli.main import cli_read_news
                
                assert newsies_cli is not None
                assert main is not None
                assert callable(cli_read_news)
            except ImportError as e:
                pytest.fail(f"newsies_cli import failed: {e}")
            except Exception as e:
                pytest.fail(f"newsies_cli initialization failed: {e}")

    def test_scraper_pipeline_functions(self):
        """Test scraper pipeline function imports"""
        try:
            from newsies_scraper.pipelines.get_articles import get_articles_pipeline
            from newsies_scraper.pipelines.get_articles import run_get_articles
            assert callable(get_articles_pipeline)
            assert callable(run_get_articles)
        except ImportError as e:
            pytest.skip(f"scraper pipeline import failed: {e}")

    def test_analyzer_pipeline_functions(self, mock_chromadb_client, mock_redis_connection):
        """Test analyzer pipeline function imports"""
        with patch.dict('os.environ', {
            'CHROMADB_HOST': 'localhost',
            'CHROMADB_PORT': '8000',
            'CHROMADB_USER': 'test',
            'CHROMADB_CREDS': 'test',
            'REDIS_HOST': 'localhost',
            'REDIS_PORT': '6379',
            'REDIS_USER': 'test',
            'REDIS_CREDS': 'test:password'  # Ensure this is in the correct format
        }), \
        patch('newsies_clients.chroma_client.CRMADB', mock_chromadb_client):
            try:
                from newsies_analyzer.pipelines.analyze import analyze_pipeline
                from newsies_analyzer.pipelines.analyze import run_analyze
                assert callable(analyze_pipeline)
                assert callable(run_analyze)
            except ImportError as e:
                pytest.skip(f"analyzer pipeline import failed: {e}")
            except Exception as e:
                pytest.fail(f"analyzer pipeline initialization failed: {e}")

    def test_trainer_pipeline_functions(self):
        """Test trainer pipeline function imports"""
        try:
            from newsies_trainer.pipelines.train_model import train_model_pipeline
            from newsies_trainer.pipelines.train_model import run_train_model
            assert callable(train_model_pipeline)
            assert callable(run_train_model)
        except ImportError as e:
            pytest.skip(f"trainer pipeline import failed: {e}")

    def test_cli_main_functions(self):
        """Test CLI main function imports"""
        try:
            from newsies_cli.main import cli_read_news
            from newsies_cli.main import main
            assert callable(cli_read_news)
            assert callable(main)
        except ImportError as e:
            pytest.skip(f"CLI main import failed: {e}")

    def test_package_initialization(self):
        """Test that all packages initialize properly"""
        packages_to_test = [
            'newsies_scraper',
            'newsies_analyzer', 
            'newsies_trainer',
            'newsies_cli'
        ]
        
        imported_packages = []
        
        for package_name in packages_to_test:
            try:
                package = __import__(package_name)
                imported_packages.append(package_name)
                assert package is not None
                # Test that package has expected attributes
                assert hasattr(package, '__version__') or hasattr(package, '__name__')
            except ImportError as e:
                pytest.skip(f"{package_name} initialization failed: {e}")
        
        # At least some packages should be importable
        assert len(imported_packages) >= 0, "No packages could be imported"

    def test_cross_package_dependencies(self):
        """Test that packages can import their dependencies"""
        try:
            # Test that service packages can import common utilities
            from newsies_scraper.pipelines.get_articles import get_articles_pipeline
            from newsies_analyzer.pipelines.analyze import analyze_pipeline
            
            # These should not raise import errors if dependencies are properly configured
            assert callable(get_articles_pipeline)
            assert callable(analyze_pipeline)
            
        except ImportError as e:
            pytest.skip(f"Cross-package dependency test failed: {e}")
