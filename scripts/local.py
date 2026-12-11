"""Foreground service commands shared by Windows, macOS and Linux."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "check"))
    parser.add_argument("--env-file", default=".env")
    args = parser.parse_args()
    os.chdir(ROOT)
    from dotenv import load_dotenv

    env_file = ROOT / args.env_file
    if not env_file.is_file():
        parser.error(f"Configuration file is missing: {env_file}")
    load_dotenv(env_file, override=True)
    if args.command == "check":
        import torch

        from app.core.config import get_settings
        from app.inference.catalog import model_catalog

        settings = get_settings()
        print("PyTorch:", torch.__version__)
        print("CUDA:", torch.cuda.is_available(), "MPS:", torch.backends.mps.is_available())
        for spec in model_catalog(settings).values():
            print(spec.model_id, "assets ready" if spec.available else "assets missing")
        return
    from app.core.config import get_settings

    settings = get_settings()
    import uvicorn

    uvicorn.run("app.main:app", host=settings.ai_host, port=settings.ai_port, workers=1)


if __name__ == "__main__":
    main()
