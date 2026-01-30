"""GPU and device management utilities."""

import torch


def get_device(device: str = "auto") -> torch.device:
    """
    Get the appropriate device for training/inference.
    
    Args:
        device: Device specification ("auto", "cuda", "cpu")
               "auto" automatically selects cuda if available
    
    Returns:
        torch.device object
    
    Example:
        >>> device = get_device()
        >>> print(device)
        cuda:0
        >>> model = model.to(device)
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    return torch.device(device)


def print_gpu_info() -> None:
    """Print GPU information if available."""
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
        props = torch.cuda.get_device_properties(0)
        print(f"Total Memory: {props.total_memory / 1e9:.2f} GB")
        print(f"Available Memory: {torch.cuda.mem_get_info()[0] / 1e9:.2f} GB")
    else:
        print("No GPU available, using CPU")
