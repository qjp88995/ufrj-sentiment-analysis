"""Pytest configuration and fixtures."""

import pytest
from pathlib import Path
import torch


@pytest.fixture(scope="session")
def project_root():
    """Return the project root directory."""
    return Path(__file__).parent.parent


@pytest.fixture(scope="session")
def data_dir(project_root):
    """Return the data directory."""
    return project_root / "data"


@pytest.fixture(scope="session")
def test_data_dir(project_root):
    """Return the test data directory."""
    test_dir = project_root / "tests" / "test_data"
    test_dir.mkdir(exist_ok=True)
    return test_dir


@pytest.fixture(scope="function")
def sample_review():
    """Provide a sample movie review for testing."""
    return "This movie is absolutely fantastic! Great acting and amazing plot."


@pytest.fixture(scope="function")
def sample_reviews():
    """Provide a list of sample reviews for testing."""
    return [
        "This movie is absolutely fantastic! Great acting and amazing plot.",
        "Terrible movie. Waste of time and money.",
        "Average film. Nothing special but watchable.",
    ]


@pytest.fixture(scope="function")
def device():
    """Return the device to use for testing."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(autouse=True)
def reset_random_seeds():
    """Reset random seeds before each test."""
    import random
    import numpy as np
    
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
