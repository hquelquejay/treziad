#!/usr/bin/env python3
"""compile.py - Build carma_model_core.so."""

import shutil
import subprocess
import sys
from pathlib import Path


def main():
    here = Path(__file__).parent.resolve()
    cc = next((c for c in ("gcc","cc","clang") if shutil.which(c)), None)
    if not cc:
        sys.exit("No C compiler found")
    src, out = here/"carma_model_core.c", here/"carma_model_core.so"
    # Remove -march=native if array of jobs on CPUs with different architectures
    cmd = [cc, "-O3", "-march=native", "-shared", "-fPIC",
           "-o", str(out), str(src), "-lm"]
    print(" ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(r.stderr, file=sys.stderr); sys.exit(1)
    print(f"OK: {out.name}")

if __name__ == "__main__":
    main()
