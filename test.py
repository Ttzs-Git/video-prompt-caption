import transformers
try:
    from transformers import VideoLlavaProcessor
    print(f"Success! Transformers version: {transformers.__version__}")
    print("VideoLlavaProcessor imported correctly.")
except ImportError as e:
    print(f"Failed: {e}")
    