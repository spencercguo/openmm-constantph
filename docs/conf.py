"""Sphinx configuration for OpenMM Constant pH (openmm_constantph)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent
REPO_ROOT = DOCS_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

# -- Project information -----------------------------------------------------

project = "OpenMM Constant pH"
copyright = "2026, Spencer Guo"
author = "Spencer Guo"
version = "0.1"
release = "0.1.0"

# -- Doxygen XML generation for Breathe --------------------------------------

DOXYGEN_XML_DIR = DOCS_DIR / "_build" / "doxygen" / "xml"
CONSTANTPH_HEADER = REPO_ROOT / "openmm" / "openmmapi" / "include" / "openmm" / "ConstantPHForce.h"

if CONSTANTPH_HEADER.exists():
    DOXYGEN_XML_DIR.parent.mkdir(parents=True, exist_ok=True)
    import shutil

    doxygen_exe = (
        os.environ.get("DOXYGEN")
        or shutil.which("doxygen")
        or str(Path(sys.executable).resolve().parent / "doxygen")
    )
    if Path(doxygen_exe).exists() or shutil.which(doxygen_exe):
        subprocess.run(
            [str(Path(doxygen_exe).resolve()) if Path(doxygen_exe).exists() else doxygen_exe, str(DOCS_DIR / "Doxyfile")],
            cwd=str(DOCS_DIR),
            check=True,
        )

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "breathe",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
source_suffix = ".rst"
master_doc = "index"

# -- Autodoc and Napoleon (matching OpenMM Python API conventions) -----------

autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
    "member-order": "bysource",
}
autodoc_mock_imports = ["openmm", "openmm.app", "openmm.unit"]
autodoc_typehints = "description"

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = False
napoleon_use_admonition_for_examples = False
napoleon_use_admonition_for_notes = False
napoleon_use_admonition_for_references = False
napoleon_use_ivar = True
napoleon_use_param = True
napoleon_use_rtype = True

# -- Breathe (C++ API via Doxygen XML) ---------------------------------------

breathe_projects = {
    "openmm_constantph": str(DOXYGEN_XML_DIR),
}
breathe_default_project = "openmm_constantph"
breathe_default_members = ("members",)

# -- HTML output (Furo theme) ------------------------------------------------

html_theme = "furo"
html_title = "OpenMM Constant pH"
html_theme_options = {
    "source_repository": "https://github.com/spencercguo/openmm-constantph",
    "source_branch": "main",
    "source_directory": "docs/",
}
pygments_style = "sphinx"
pygments_dark_style = "monokai"
