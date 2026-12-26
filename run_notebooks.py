"""Execute both notebooks without a server, preserving their saved cell outputs."""
from pathlib import Path

import matplotlib
import nbformat
from IPython.core.interactiveshell import InteractiveShell

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def main():
    from contextlib import chdir

    shell = InteractiveShell.instance()
    for path in (ROOT / "notebooks/01_peer_teaching_l1.ipynb", ROOT / "final_project.ipynb"):
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        shell.reset(new_session=True)
        with chdir(path.parent):
            for number, cell in enumerate(notebook.cells, start=1):
                if cell.cell_type == "code":
                    print(f"{path.name} • cell {number}", flush=True)
                    shell.run_cell(cell.source).raise_error()
                    plt.close("all")
        print(f"{path.name} passed")


if __name__ == "__main__":
    main()
