"""Run the code cells of every notebook as a script, with the network blocked."""

import json
import runpy
import socket
import tempfile
from pathlib import Path
from unittest.mock import patch


def deny_network(*args, **kwargs):
    raise RuntimeError("Network disabled during notebook smoke check")


def run_notebook(path: Path) -> None:
    cells = json.loads(path.read_text())["cells"]
    code = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    with tempfile.TemporaryDirectory() as folder:
        script = Path(folder) / f"{path.stem}.py"
        script.write_text("\n".join(code))
        runpy.run_path(str(script))


if __name__ == "__main__":
    with (
        patch.object(socket.socket, "connect", deny_network),
        patch.object(socket, "create_connection", deny_network),
    ):
        for notebook in sorted(Path("notebooks").glob("*.ipynb")):
            run_notebook(notebook)
            print(f"PASS {notebook}")
