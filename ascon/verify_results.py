#!/usr/bin/env python3
"""Unified ASCON verification entrypoint.

Python 3.8+, standard library only.
"""

import subprocess
import sys
from pathlib import Path

ASCON_DIR = Path(__file__).resolve().parent


def main():
    case_dir = ASCON_DIR / "5r-ascon-hash256-sfs"
    cmd = [
        sys.executable,
        "-B",
        "verification/verify_collisions.py",
        "--markdown",
        "abstract_5r_ascon_hash256_sfs_practical_collision.md",
        "--negative-controls",
    ]
    print("==> 5-Round Ascon-Hash256 Strict SFS Collision")
    proc = subprocess.run(cmd, cwd=case_dir)
    if proc.returncode != 0:
        print("[FAIL] 5-Round Ascon-Hash256 Strict SFS Collision")
        return proc.returncode
    print("[PASS] 5-Round Ascon-Hash256 Strict SFS Collision")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
