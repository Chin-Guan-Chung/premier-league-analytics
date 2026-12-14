"""Execute a notebook headlessly from the project root, e.g. in the scheduled GitHub Actions run.

Usage: python scripts/run_notebook.py NOTEBOOK [OUTPUT]
The executed copy (with outputs) is written to OUTPUT, or over NOTEBOOK if OUTPUT is not given.
Exits non-zero if any cell fails, so the workflow stops before committing anything.
"""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent


def main(notebook, output=None):
    nb = nbformat.read(notebook, as_version=4)
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.write(nb, output or notebook)
    print(f"Executed {notebook} → {output or notebook}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(*sys.argv[1:])
