"""Execute HDFS feature/model notebooks in order and save their outputs."""
from pathlib import Path
import subprocess
import sys

import nbformat
from nbclient import NotebookClient

NOTEBOOKS = ["02_features.ipynb", "03_baselines.ipynb",
             "04_trees.ipynb", "05_evaluation.ipynb", "06_isolation_forest.ipynb", "00_overview.ipynb"]
ALIASES = {f"hdfs1_{name}": name for name in NOTEBOOKS if not name.startswith("00")}


class ProgressClient(NotebookClient):
    def process_message(self, msg, cell, cell_index):
        if msg.get("msg_type") == "stream":
            value = msg["content"].get("text", "")
            if value.startswith(("Fit:", "Parse:", "Drain fitted:", "Searching", "Done:",
                                 "Learning curve:", "Reusing", "Saved pipeline:", "Isolation Forest")):
                print(value, end="", flush=True)
        return super().process_message(msg, cell, cell_index)


def main(names=None):
    root = Path(__file__).resolve().parents[1]
    for name in names or NOTEBOOKS:
        name = ALIASES.get(name, name)
        if name not in NOTEBOOKS:
            raise ValueError(f"Choose from {NOTEBOOKS}")
        path = root / "notebooks/ml/wtislve" / name
        notebook = nbformat.read(path, 4)
        print(f"Executing {name}", flush=True)

        def checkpoint(**kwargs):
            nbformat.write(notebook, path)

        client = ProgressClient(notebook, timeout=3600, kernel_name="python3",
                                resources={"metadata": {"path": str(root)}},
                                on_cell_executed=checkpoint)
        try:
            client.execute()
        finally:
            nbformat.write(notebook, path)
        print(f"Saved {name}", flush=True)
        if name in {"05_evaluation.ipynb", "06_isolation_forest.ipynb"}:
            subprocess.run([sys.executable, "-m", "util.ml_metrics"], cwd=root, check=True)


if __name__ == "__main__":
    main(sys.argv[1:])
