"""torch.hub entry points for open-perch.

    import torch
    model = torch.hub.load("CMGeldenhuys/open-perch", "perch_v2", weights="DEFAULT")

Entry points: ``perch_v1``, ``perch_v2``, ``surfperch``.  See
``torch.hub.help("CMGeldenhuys/open-perch", "perch_v2")``.
"""

import os
import sys

dependencies = ["torch", "torchaudio", "timm", "numpy"]

# The package lives under src/; make this checkout's copy importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from open_perch.hub import perch_v1, perch_v2, surfperch  # noqa: E402, F401
