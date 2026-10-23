"""Source-checkout entry point; installing the package also provides sym3dad."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from sym3dad.cli import main

if __name__ == "__main__":
    main()
