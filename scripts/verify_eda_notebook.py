"""Execute EDA notebook code cells in order without editing the notebook."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from IPython.display import display


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    notebook = json.loads((ROOT / "notebooks/01_eda.ipynb").read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    namespace = {"__name__": "__main__", "display": display}
    for number, cell in enumerate(code_cells, start=1):
        source = "".join(cell["source"])
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(source, f"EDA code cell {number}", "exec"), namespace)
        print(f"EDA code cell {number}/{len(code_cells)}: OK", flush=True)


if __name__ == "__main__":
    main()
