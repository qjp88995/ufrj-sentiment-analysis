"""Setup script for sentiment-analysis-tcc package."""

from setuptools import setup, find_packages
from pathlib import Path

# Read the contents of README file
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding="utf-8") if (this_directory / "README.md").exists() else ""

setup(
    name="sentiment-analysis-tcc",
    version="0.1.0",
    description="IMDB Sentiment Analysis for TCC - Interpretability Focus",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Your Name",
    author_email="your.email@example.com",
    url="https://github.com/yourusername/sentiment-analysis2",
    packages=find_packages(exclude=["tests", "notebooks", "docs"]),
    python_requires=">=3.11",
    install_requires=[
        "torch>=2.2.0",
        "transformers>=4.36.0",
        "datasets>=2.16.0",
        "scikit-learn>=1.4.0",
        "pandas>=2.2.0",
        "numpy>=1.26.0",
        "lime>=0.2.0",
        "shap>=0.44.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=24.1.0",
            "flake8>=7.0.0",
            "mypy>=1.8.0",
        ]
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
