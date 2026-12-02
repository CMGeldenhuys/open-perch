"""torch.hub entry points for open-perch.

    import torch
    model = torch.hub.load(
        "CMGeldenhuys/open-perch", "perch_v2", weights="DEFAULT", trust_repo=True
    )

``trust_repo=True`` skips torch.hub's ``(y/N)`` prompt, which fails with
``EOFError`` in scripts and CI.  torch.hub loads the repository's ``master``
branch by default; pin a release tag, e.g. ``"CMGeldenhuys/open-perch:v0.1.0"``.
An ``open_perch`` already imported in the process (e.g. a pip install) is used
instead of this checkout, with a warning.

Entry points: ``perch_v1``, ``perch_v2``, ``surfperch``.  See
``torch.hub.help("CMGeldenhuys/open-perch", "perch_v2")``.
"""

import os
import sys
import warnings

dependencies = ["torch", "torchaudio", "timm", "numpy"]

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")

# An open_perch imported earlier (e.g. a pip install) is the one Python uses.
_loaded = sys.modules.get("open_perch")
if _loaded is not None:
    _loaded_file = getattr(_loaded, "__file__", None)
    if _loaded_file is None or not os.path.realpath(_loaded_file).startswith(
        os.path.realpath(_SRC) + os.sep
    ):
        warnings.warn(
            f"open_perch is already imported from {_loaded_file}, not from this "
            f"checkout ({_SRC}); torch.hub uses the already-imported copy.",
            stacklevel=2,
        )

# The package lives under src/; make this checkout's copy importable, for the
# import only.
sys.path.insert(0, _SRC)
try:
    from open_perch.hub import perch_v1, perch_v2, surfperch  # noqa: F401
finally:
    sys.path.remove(_SRC)
