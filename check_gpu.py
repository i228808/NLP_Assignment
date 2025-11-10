"""
Check if GPU is recognized by PyTorch
"""
import sys

print("=" * 60)
print("PyTorch GPU Detection Check")
print("=" * 60)
print()

# Check if PyTorch is installed
try:
    import torch
    print("✓ PyTorch is installed")
    print(f"  Version: {torch.__version__}")
except ImportError:
    print("✗ PyTorch is not installed!")
    print("\nTo install PyTorch with CUDA support, run:")
    print("  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    sys.exit(1)

print()
print("-" * 60)
print("CUDA Information:")
print("-" * 60)

# Check CUDA availability
cuda_available = torch.cuda.is_available()
print(f"CUDA Available: {cuda_available}")

if cuda_available:
    print(f"✓ GPU is recognized by PyTorch!")
    print()
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"cuDNN Version: {torch.backends.cudnn.version()}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    print()
    
    # Details for each GPU
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}:")
        print(f"  Name: {torch.cuda.get_device_name(i)}")
        print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GB")
        print(f"  Compute Capability: {torch.cuda.get_device_properties(i).major}.{torch.cuda.get_device_properties(i).minor}")
        print()
    
    # Current GPU
    print(f"Current GPU: {torch.cuda.current_device()}")
    print(f"Current GPU Name: {torch.cuda.get_device_name(torch.cuda.current_device())}")
    
    print()
    print("-" * 60)
    print("Testing GPU Computation:")
    print("-" * 60)
    
    # Test tensor operation on GPU
    try:
        x = torch.rand(3, 3).cuda()
        y = torch.rand(3, 3).cuda()
        z = x + y
        print("✓ GPU computation test successful!")
        print(f"  Test tensor device: {z.device}")
        print(f"  Test tensor shape: {z.shape}")
    except Exception as e:
        print(f"✗ GPU computation test failed: {e}")
else:
    print("✗ GPU is NOT recognized by PyTorch")
    print()
    print("Possible reasons:")
    print("  1. CUDA is not installed on your system")
    print("  2. PyTorch was installed without CUDA support (CPU-only version)")
    print("  3. NVIDIA drivers are not installed or outdated")
    print("  4. GPU is not CUDA-compatible")
    print()
    print("To install PyTorch with CUDA 11.8 support, run:")
    print("  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    print()
    print("Or for CUDA 12.1:")
    print("  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")

print()
print("=" * 60)

# Additional system info
print()
print("Python Version:", sys.version.split()[0])
print("Platform:", sys.platform)
print()
print("=" * 60)

