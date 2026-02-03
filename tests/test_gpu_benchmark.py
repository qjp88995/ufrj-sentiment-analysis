"""GPU benchmark tests."""

import pytest
import torch
import time
from transformers import BertTokenizer, BertForSequenceClassification


@pytest.mark.gpu
class TestGPUBenchmark:
    """GPU performance benchmark tests."""
    
    def test_gpu_memory_allocation(self):
        """Test GPU memory allocation performance."""
        if not torch.cuda.is_available():
            pytest.skip("GPU not available")
        
        # Clear cache
        torch.cuda.empty_cache()
        
        # Get initial memory
        initial_memory = torch.cuda.memory_allocated()
        
        # Allocate large tensor
        size = (10000, 10000)
        start_time = time.time()
        tensor = torch.rand(size, device='cuda')
        allocation_time = time.time() - start_time
        
        # Get final memory
        final_memory = torch.cuda.memory_allocated()
        memory_used = (final_memory - initial_memory) / 1e9  # GB
        
        print(f"\n  Allocated {size} tensor in {allocation_time:.4f}s")
        print(f"  Memory used: {memory_used:.2f} GB")
        
        assert tensor.is_cuda
        assert allocation_time < 1.0, "Memory allocation too slow"
        
        # Cleanup
        del tensor
        torch.cuda.empty_cache()
    
    def test_matrix_multiplication_speed(self):
        """Test GPU matrix multiplication performance."""
        if not torch.cuda.is_available():
            pytest.skip("GPU not available")
        
        torch.cuda.empty_cache()
        
        # Create large matrices
        size = (5000, 5000)
        a = torch.rand(size, device='cuda')
        b = torch.rand(size, device='cuda')
        
        # Warm up
        _ = torch.matmul(a, b)
        torch.cuda.synchronize()
        
        # Benchmark
        start_time = time.time()
        for _ in range(10):
            c = torch.matmul(a, b)
            torch.cuda.synchronize()
        total_time = time.time() - start_time
        avg_time = total_time / 10
        
        print(f"\n  Matrix multiplication ({size}): {avg_time:.4f}s per operation")
        print(f"  Throughput: {(size[0] * size[1] * size[1] * 2) / avg_time / 1e9:.2f} GFLOPS")
        
        assert c.is_cuda
        assert avg_time < 1.0, "Matrix multiplication too slow"
        
        del a, b, c
        torch.cuda.empty_cache()
    
    def test_bert_model_loading(self):
        """Test BERT model loading on GPU."""
        if not torch.cuda.is_available():
            pytest.skip("GPU not available")
        
        torch.cuda.empty_cache()
        
        # Load tokenizer and model
        start_time = time.time()
        tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        model = BertForSequenceClassification.from_pretrained(
            'bert-base-uncased',
            num_labels=2
        )
        loading_time = time.time() - start_time
        
        # Move to GPU
        start_time = time.time()
        model = model.to('cuda')
        gpu_transfer_time = time.time() - start_time
        
        print(f"\n  BERT model loading: {loading_time:.2f}s")
        print(f"  GPU transfer: {gpu_transfer_time:.2f}s")
        
        # Test inference
        sample_text = "This is a test review for benchmarking."
        inputs = tokenizer(sample_text, return_tensors='pt', padding=True, truncation=True)
        inputs = {k: v.to('cuda') for k, v in inputs.items()}
        
        model.eval()
        with torch.no_grad():
            start_time = time.time()
            outputs = model(**inputs)
            inference_time = time.time() - start_time
        
        print(f"  Single inference: {inference_time:.4f}s")
        
        assert outputs.logits.is_cuda
        assert inference_time < 1.0, "BERT inference too slow"
        
        del model, tokenizer, inputs, outputs
        torch.cuda.empty_cache()
    
    def test_batch_processing_throughput(self):
        """Test batch processing throughput."""
        if not torch.cuda.is_available():
            pytest.skip("GPU not available")
        
        torch.cuda.empty_cache()
        
        # Create dummy data
        batch_sizes = [16, 32, 64]
        seq_length = 128
        hidden_size = 768
        
        results = {}
        
        for batch_size in batch_sizes:
            # Create random input
            inputs = torch.rand(batch_size, seq_length, hidden_size, device='cuda')
            
            # Simple linear layer (simulating transformer layer)
            layer = torch.nn.Linear(hidden_size, hidden_size).cuda()
            
            # Warm up
            _ = layer(inputs)
            torch.cuda.synchronize()
            
            # Benchmark
            start_time = time.time()
            for _ in range(10):
                output = layer(inputs)
                torch.cuda.synchronize()
            total_time = time.time() - start_time
            avg_time = total_time / 10
            throughput = batch_size / avg_time
            
            results[batch_size] = {
                'avg_time': avg_time,
                'throughput': throughput
            }
            
            print(f"\n  Batch size {batch_size}:")
            print(f"    Avg time: {avg_time:.4f}s")
            print(f"    Throughput: {throughput:.1f} samples/s")
            
            del inputs, layer, output
        
        # Verify throughput increases with batch size (up to a point)
        assert results[32]['throughput'] > results[16]['throughput'], \
            "Throughput should increase with batch size"
        
        torch.cuda.empty_cache()
    
    def test_gpu_memory_stats(self):
        """Print GPU memory statistics."""
        if not torch.cuda.is_available():
            pytest.skip("GPU not available")
        
        torch.cuda.empty_cache()
        
        # Get memory info
        props = torch.cuda.get_device_properties(0)
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        total = props.total_memory / 1e9
        
        print("\n" + "=" * 60)
        print("GPU Memory Statistics:")
        print("=" * 60)
        print(f"  Device: {props.name}")
        print(f"  Total memory: {total:.2f} GB")
        print(f"  Currently allocated: {allocated:.2f} GB")
        print(f"  Currently reserved: {reserved:.2f} GB")
        print(f"  Available: {total - reserved:.2f} GB")
        print(f"  CUDA capability: sm_{props.major}{props.minor}")
        print(f"  Multi-processor count: {props.multi_processor_count}")
        print("=" * 60)
        
        # Verify we have enough memory
        assert total > 10.0, "GPU should have at least 10GB memory"
        assert (total - reserved) > 5.0, "Should have at least 5GB available"
