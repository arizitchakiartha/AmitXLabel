"""Install project dependencies in the active Python environment."""
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

requirements = Path(__file__).with_name("requirements.txt")
subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(requirements)], check=True)
for package in ("transformers", "huggingface-hub", "pyarrow", "torch", "accelerate"):
    print(package, version(package))
