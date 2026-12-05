"""Execute HDFS feature/model notebooks in order and save their outputs."""
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient

NOTEBOOKS = ["hdfs1_02_features.ipynb", "hdfs1_03_baselines.ipynb",
             "hdfs1_04_trees.ipynb", "hdfs1_05_evaluation.ipynb"]


class ProgressClient(NotebookClient):
    def process_message(self, msg, cell, cell_index):
        if msg.get("msg_type") == "stream":
            value = msg["content"].get("text", "")
            if value.startswith(("Fit:", "Parse:", "Drain fitted:", "Searching", "Done:",
                                 "Learning curve:", "Reusing", "Saved pipeline:")):
                print(value, end="", flush=True)
        return super().process_message(msg, cell, cell_index)


def main(names=None):
    root = Path(__file__).resolve().parents[1]
    for name in names or NOTEBOOKS:
        if name not in NOTEBOOKS:
            raise ValueError(f"Choose from {NOTEBOOKS}")
        path = root / "notebooks" / name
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


if __name__ == "__main__":
    main(sys.argv[1:])
