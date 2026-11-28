import os

# Keep service tests deterministic even when the local AI .env selects a real model.
os.environ["INFERENCE_PROVIDER"] = "mock"
