#!/usr/bin/env python3
"""Install/update project dependencies through uv, targeting the vox venv.

Prerequisite: run create_venv.sh (or create_venv.ps1) once to create 'vox'
and install uv into it. Then activate vox and run:

    python installer.py

This script reads requirements.txt, generates/updates pyproject.toml, locks
dependencies, and syncs the 'vox' environment using uv. It re-locks
automatically whenever requirements.txt drifts from pyproject.toml.
"""

from __future__ import annotations

import logging
import os
import subprocess
import tomllib
from pathlib import Path
from typing import Iterable

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

ROOT = Path(__file__).resolve().parent
REQUIREMENTS_FILE = ROOT / "requirements.txt"
PYPROJECT_FILE = ROOT / "pyproject.toml"
LOCKFILE = ROOT / "uv.lock"
VENV_DIR = ROOT / "vox"

# Force uv to operate on 'vox' instead of creating its own '.venv'.
# UV_PROJECT_ENVIRONMENT accepts a path to the venv directory uv should use.
UV_ENV = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(VENV_DIR)}


def parse_requirements(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing requirements file: {path}")
    deps: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        deps.append(text)
    return deps


def build_pyproject(dependencies: Iterable[str]) -> str:
    dep_lines = ",\n".join(f'    "{dep}"' for dep in dependencies)
    return (
        "[project]\n"
        'name = "d4g-installer"\n'
        'version = "0.1.0"\n'
        'requires-python = ">=3.12"\n'
        f"dependencies = [\n{dep_lines}\n]\n"
    )


def run_uv(args: list[str]) -> None:
    cmd = ["uv", *args]
    logging.info("Running: %s", " ".join(cmd))
    completed = subprocess.run(cmd, env=UV_ENV, capture_output=True, text=True)
    if completed.returncode != 0:
        logging.error("Command failed: %s", " ".join(cmd))
        logging.error("stdout:\n%s", completed.stdout)
        logging.error("stderr:\n%s", completed.stderr)
        raise RuntimeError(f"uv command failed: {' '.join(cmd)}")
    if completed.stdout.strip():
        logging.info(completed.stdout.strip())


def ensure_prerequisites() -> None:
    if not VENV_DIR.exists():
        raise RuntimeError(
            f"{VENV_DIR} not found. Run create_venv.sh (or create_venv.ps1) first."
        )
    try:
        run_uv(["--version"])
    except FileNotFoundError as exc:
        raise RuntimeError(
            "uv not found on PATH. Activate vox first: 'source vox/bin/activate' "
            "(or '.\\vox\\Scripts\\Activate.ps1' on Windows)."
        ) from exc


def current_pyproject_deps() -> list[str]:
    if not PYPROJECT_FILE.exists():
        return []
    with PYPROJECT_FILE.open("rb") as f:
        data = tomllib.load(f)
    return data.get("project", {}).get("dependencies", [])


def deps_match(current: list[str], new: list[str]) -> bool:
    return sorted(current) == sorted(new)

def log_installed_packages() -> None:
    """Dump the resolved environment after sync.

    Useful when a runtime error names a missing transitive dep
    (protobuf, tiktoken, accelerate ...): grep this log instead of
    spelunking through transformers' error messages.
    """
    try:
        completed = subprocess.run(
            ["uv", "pip", "list", "--format=columns"],
            env=UV_ENV, capture_output=True, text=True, check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        logging.warning("Could not list installed packages: %s", e)
        return
    logging.info("Installed packages in %s:\n%s",
                 VENV_DIR, completed.stdout.strip())


def main() -> None:
    ensure_prerequisites()

    deps = parse_requirements(REQUIREMENTS_FILE)
    needs_relock = False

    if PYPROJECT_FILE.exists():
        if not deps_match(current_pyproject_deps(), deps):
            logging.info("requirements.txt drift detected — updating pyproject.toml.")
            PYPROJECT_FILE.write_text(build_pyproject(deps), encoding="utf-8")
            needs_relock = True
        else:
            logging.info("pyproject.toml already matches requirements.txt.")
    else:
        logging.info("Creating pyproject.toml from requirements.txt.")
        PYPROJECT_FILE.write_text(build_pyproject(deps), encoding="utf-8")
        needs_relock = True

    if needs_relock or not LOCKFILE.exists():
        logging.info("Locking dependencies...")
        run_uv(["lock"])
    else:
        logging.info("Lockfile is current.")

    logging.info("Syncing the 'vox' environment...")
    run_uv(["sync"])
    logging.info("Done. Dependencies installed in %s.", VENV_DIR)
    log_installed_packages()


if __name__ == "__main__":
    main()
