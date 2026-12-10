"""Find the pinned official reference extensions in a local upstream checkout."""

import hashlib
import os
from pathlib import Path


_PROVIDERS = {
    "arch": ("_reference_model", "ebc42b646544c47026a6b616a32ca878b496b016762ef1624c09355d10c5bf30"),
    "cost": ("_capacity", "29d13149649a7afb9f6499faacb91a3bcbd2d7efa154c0679dc0fde3cecc3dd2"),
    "noc": ("_model_support", "12b8fcd602b8de447899d40b082f7cbd6cf19fed67ee37147b72f93a4c3c568b"),
}


def add_reference_directory(package, search_path):
    root = os.environ.get("DEEPSTACK_REFERENCE_ROOT")
    if root:
        directory = Path(root).resolve() / "src/deepstack/mosaic" / package
        name, digest = _PROVIDERS[package]
        extension = directory / f"{name}.cpython-311-x86_64-linux-gnu.so"
        if hashlib.sha256(extension.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Expected DeepStack 17e21bf reference extension: {extension}")
        search_path.append(str(directory))
