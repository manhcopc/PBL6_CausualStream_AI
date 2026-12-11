"""Create an isolated Python 3.11 environment on macOS, Windows or Linux."""

import argparse
import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", default=".venv-portable")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        parser.error("Use Python 3.11 to install the pinned runtime.")
    target = ROOT / args.venv
    python = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        venv.EnvBuilder(with_pip=True).create(target)
    subprocess.run([str(python), "-m", "pip", "install", "--upgrade", "pip"], check=True)
    if args.device == "mps" and sys.platform != "darwin":
        parser.error("MPS requires macOS. Select cuda or cpu.")
    torch_args = [str(python), "-m", "pip", "install", "torch==2.5.1", "torchvision==0.20.1"]
    if args.device == "cuda":
        torch_args += ["--index-url", "https://download.pytorch.org/whl/cu124"]
    elif args.device == "cpu" and sys.platform != "darwin":
        torch_args += ["--index-url", "https://download.pytorch.org/whl/cpu"]
    subprocess.run(torch_args, check=True)
    subprocess.run(
        [str(python), "-m", "pip", "install", "-e", ".[real,person,edge,dev]"], cwd=ROOT, check=True
    )
    print("Environment ready:", python)
    print("Read PORTABLE_SETUP.md for configuration and model assets.")


if __name__ == "__main__":
    main()
