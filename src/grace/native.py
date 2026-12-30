"""Optional host-native build of the trusted portable export."""

from __future__ import annotations

import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from .errors import GraceError


def build_native(source: Path, out: Path) -> None:
    """Compile a Grace-produced export, without holding a database transaction."""
    if out.exists():
        raise FileExistsError(out)
    if find_spec("nuitka") is None:
        raise GraceError("native export needs the native extra and a C compiler")
    filename = "program.exe" if os.name == "nt" else "program.bin"
    # Build next to the destination so an exclusive hard link can publish the
    # complete file atomically, even if another process creates the same target.
    with TemporaryDirectory(dir=out.parent, prefix=".grace-build-") as temp:
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "nuitka",
                "--mode=onefile",
                "--jobs=4",
                "--remove-output",
                f"--output-filename={filename}",
                str(source.resolve()),
            ],
            cwd=temp,
            stdin=subprocess.DEVNULL,
            env={k: v for k, v in os.environ.items() if not k.startswith(("OPENAI_", "GRACE_"))},
            check=False,
        )
        binary = Path(temp) / filename
        if result.returncode or not binary.is_file():
            raise GraceError("native build failed; see the compiler diagnostics")
        os.link(binary, out)
