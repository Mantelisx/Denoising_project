"""Remove result/<name> folders: python -m denoise_lib.clean name [name ...]"""
import shutil
import sys

from .audio import RESULT_ROOT

for name in sys.argv[1:]:
    target = RESULT_ROOT / name
    if target.is_dir():
        shutil.rmtree(target)
        print(f"removed {target}")
    else:
        print(f"nothing to remove for '{name}'")
