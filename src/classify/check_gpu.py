import torch

print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("CUDA version (torch):", torch.version.cuda)
    print("Number of GPUs:", torch.cuda.device_count())
    print("GPU 0 name:", torch.cuda.get_device_name(0))
else:
    print("\n❌ CUDA not available.")
    print("➡️ Soit PyTorch n'est pas installé avec CUDA, soit les drivers NVIDIA/CUDA ne sont pas détectés.")