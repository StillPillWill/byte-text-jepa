#!/usr/bin/env python3
"""Default job entrypoint executed by colab_worker.py.

Updated via git push whenever a new experiment is dispatched to the Colab T4 worker.
Currently dispatches directly to colab_t4_verify.py using env vars from colab_job.json.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    rc = subprocess.call([sys.executable, "-u", str(HERE / "colab_t4_verify.py")])
    sys.exit(rc)


if __name__ == "__main__":
    main()
