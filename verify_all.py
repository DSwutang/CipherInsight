#!/usr/bin/env python3
"""Top-level unified verification entrypoint.

Runs the archived 5-round Ascon-Hash256 Strict SFS collision verifier.
Python 3.8+, standard library only.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(label, cmd):
    print("\n==> {}".format(label))
    proc = subprocess.run(cmd, cwd=ROOT)
    ok = proc.returncode == 0
    print("    [{}] {}".format("PASS" if ok else "FAIL", label))
    return ok


def main():
    checks = [
        run_step("ASCON 5R Strict SFS collision verifier", [sys.executable, "-B", "ascon/verify_results.py"]),
    ]

    print("\n" + "=" * 54)
    if all(checks):
        print("ALL CHECKS PASSED")
        return 0
    print("SOME CHECKS FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
