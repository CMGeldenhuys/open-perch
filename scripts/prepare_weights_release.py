#!/usr/bin/env python
"""Build the converted-weights assets for a ``weights-vN`` GitHub release.

Converts v1, v2 and SurfPerch from Kaggle (needs the ``[conversion]`` extra),
names each file ``<name>-<sha256[:8]>.pt`` (the hash-prefix convention
``torch.hub.load_state_dict_from_url(check_hash=True)`` verifies), writes
``SHA256SUMS``, copies ``LICENSE`` and ``NOTICE`` (Apache-2.0 §4) and prints the ``PerchWeights`` registry lines and the ``gh``
command that uploads the release.

Usage::

    python scripts/prepare_weights_release.py --out-dir dist-weights --tag weights-v1

The release tag must not start with ``v``: ``v*`` tags publish to PyPI.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import shutil
from pathlib import Path

from open_perch.convert import convert_checkpoint, save_checkpoint

REPO = "CMGeldenhuys/open-perch"
REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS = {"v1": "perch_v1", "v2": "perch_v2", "surfperch": "surfperch"}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tag", default="weights-v1")
    args = p.parse_args(argv)
    if args.tag.startswith("v"):
        p.error("the weights tag must not start with 'v' (v* tags publish to PyPI)")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sums, registry = [], []
    for version, name in ASSETS.items():
        state_dict, meta = convert_checkpoint(version, "kaggle")
        # torch.save records the file stem inside the archive, so save under
        # the bare name and rename after hashing: the hash stays valid.
        tmp = save_checkpoint(state_dict, meta, args.out_dir / f"{name}.pt")
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        final = tmp.rename(args.out_dir / f"{name}-{digest[:8]}.pt")
        sums.append(f"{digest}  {final.name}")
        registry.append(
            f'{version}: url=".../releases/download/{args.tag}/{final.name}", sha256="{digest}"'
        )

    (args.out_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    # Apache-2.0 section 4: ship the licence and the notices with the weights.
    for name in ("LICENSE", "NOTICE"):
        shutil.copyfile(REPO_ROOT / name, args.out_dir / name)
    print("\n".join(sums))
    print("\nPerchWeights registry:\n  " + "\n  ".join(registry))
    files = " ".join(str(args.out_dir / s.split()[-1]) for s in sums)
    print(
        f"\nUpload:\n  gh release create {args.tag} --repo {REPO} "
        f"--title 'Converted weights ({args.tag})' --notes-file <notes.md> "
        f"{files} " + " ".join(str(args.out_dir / n) for n in ("SHA256SUMS", "LICENSE", "NOTICE"))
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
