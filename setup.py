from pathlib import Path
from setuptools import setup, find_packages

# Read requirements from requirements.txt
with open("requirements.txt") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith('#')]

# Read development requirements
with open("requirements-dev.txt") as f:
    dev_requirements = [line.strip() for line in f if line.strip() and not line.startswith('#')]

# Read the README for the long description
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding='utf-8')

# Get version
import newsies
_version = newsies.__version__

setup(
    name="newsies",
    version=_version,
    description="Newsies - An Interactive News Explorer with AI-powered Analysis",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Matthew A Peters",
    author_email="matthew@datadelve.net",
    license="MIT",
    url="https://github.com/matthewpeters/newsies",
    project_urls={
        "Documentation": "https://github.com/matthewpeters/newsies/tree/main/docs",
        "Source": "https://github.com/matthewpeters/newsies",
        "Tracker": "https://github.com/matthewpeters/newsies/issues",
    },
    packages=find_packages(exclude=["tests", "tests.*", "*.tests", "*.tests.*"]),
    include_package_data=True,
    python_requires=">=3.9",
    install_requires=requirements,
    extras_require={
        'dev': dev_requirements,
    },
    entry_points={
        'console_scripts': [
            'newsies=newsies.main:main',
        ],
    },
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Topic :: Scientific/Engineering',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Text Processing',
        'Topic :: Utilities',
    ],
    keywords='news nlp ai machine-learning',
)
