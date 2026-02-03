"""Tests for utility functions."""

import pytest
import torch
import numpy as np
import random
from src.utils.seed import set_seed
from src.utils.gpu import get_device, print_gpu_info


class TestSeedUtils:
    """Test random seed utilities."""
    
    def test_set_seed_reproducibility(self):
        """Test that set_seed produces reproducible results."""
        set_seed(42)
        rand1 = random.random()
        np_rand1 = np.random.rand()
        torch_rand1 = torch.rand(1).item()
        
        set_seed(42)
        rand2 = random.random()
        np_rand2 = np.random.rand()
        torch_rand2 = torch.rand(1).item()
        
        assert rand1 == rand2, "Python random not reproducible"
        assert np_rand1 == np_rand2, "NumPy random not reproducible"
        assert torch_rand1 == torch_rand2, "PyTorch random not reproducible"
    
    def test_set_seed_different_seeds(self):
        """Test that different seeds produce different results."""
        set_seed(42)
        rand1 = torch.rand(1).item()
        
        set_seed(123)
        rand2 = torch.rand(1).item()
        
        assert rand1 != rand2, "Different seeds should produce different results"


class TestGPUUtils:
    """Test GPU utility functions."""
    
    def test_get_device_auto(self):
        """Test automatic device selection."""
        device = get_device("auto")
        assert isinstance(device, torch.device)
        # Should be cuda if available, otherwise cpu
        if torch.cuda.is_available():
            assert device.type == "cuda"
        else:
            assert device.type == "cpu"
    
    def test_get_device_cuda(self):
        """Test explicit CUDA device selection."""
        device = get_device("cuda")
        assert isinstance(device, torch.device)
        assert device.type == "cuda"
    
    def test_get_device_cpu(self):
        """Test explicit CPU device selection."""
        device = get_device("cpu")
        assert isinstance(device, torch.device)
        assert device.type == "cpu"
    
    def test_print_gpu_info(self, capsys):
        """Test GPU info printing."""
        print_gpu_info()
        captured = capsys.readouterr()
        
        if torch.cuda.is_available():
            assert "GPU:" in captured.out
            assert "CUDA Version:" in captured.out
            assert "Total Memory:" in captured.out
        else:
            assert "No GPU available" in captured.out


class TestProjectImports:
    """Test that all project modules can be imported."""
    
    def test_import_data_module(self):
        """Test data module import."""
        import src.data
        assert src.data is not None
    
    def test_import_models_module(self):
        """Test models module import."""
        import src.models
        assert src.models is not None
    
    def test_import_training_module(self):
        """Test training module import."""
        import src.training
        assert src.training is not None
    
    def test_import_evaluation_module(self):
        """Test evaluation module import."""
        import src.evaluation
        assert src.evaluation is not None
    
    def test_import_interpretability_module(self):
        """Test interpretability module import."""
        import src.interpretability
        assert src.interpretability is not None
    
    def test_import_utils_module(self):
        """Test utils module import."""
        import src.utils
        assert src.utils is not None


class TestDependencies:
    """Test that all required dependencies are installed."""
    
    def test_import_torch(self):
        """Test PyTorch import."""
        import torch
        assert torch.__version__ is not None
    
    def test_import_transformers(self):
        """Test Transformers import."""
        import transformers
        assert transformers.__version__ is not None
    
    def test_import_datasets(self):
        """Test Datasets import."""
        import datasets
        assert datasets.__version__ is not None
    
    def test_import_sklearn(self):
        """Test scikit-learn import."""
        import sklearn
        assert sklearn.__version__ is not None
    
    def test_import_pandas(self):
        """Test pandas import."""
        import pandas as pd
        assert pd.__version__ is not None
    
    def test_import_numpy(self):
        """Test NumPy import."""
        import numpy as np
        assert np.__version__ is not None
    
    def test_import_lime(self):
        """Test LIME import."""
        import lime
        assert lime is not None
    
    def test_import_shap(self):
        """Test SHAP import."""
        import shap
        assert shap is not None
    
    def test_import_captum(self):
        """Test Captum import."""
        import captum
        assert captum is not None
    
    def test_import_bertviz(self):
        """Test BertViz import."""
        import bertviz
        assert bertviz is not None


@pytest.mark.gpu
class TestGPUFunctionality:
    """Test GPU-specific functionality (requires GPU)."""
    
    def test_cuda_available(self):
        """Test that CUDA is available."""
        assert torch.cuda.is_available(), "CUDA should be available for GPU tests"
    
    def test_tensor_to_gpu(self):
        """Test moving tensor to GPU."""
        if not torch.cuda.is_available():
            pytest.skip("GPU not available")
        
        tensor = torch.rand(10, 10)
        tensor_gpu = tensor.to('cuda')
        assert tensor_gpu.is_cuda, "Tensor should be on GPU"
    
    def test_simple_gpu_computation(self):
        """Test simple GPU computation."""
        if not torch.cuda.is_available():
            pytest.skip("GPU not available")
        
        a = torch.rand(100, 100).cuda()
        b = torch.rand(100, 100).cuda()
        c = torch.matmul(a, b)
        
        assert c.is_cuda, "Result should be on GPU"
        assert c.shape == (100, 100), "Result shape should be (100, 100)"
