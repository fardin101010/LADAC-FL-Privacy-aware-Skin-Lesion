"""
Layer-wise Adaptive SCAFFOLD, WARM-START but BN-UNFROZEN, wrapper for alpha_1_0.

Run:
    python src\\54_train_layerwise_scaffold_warmstart_nobnfreeze_secure_alpha10.py
"""

import sys
import importlib.util
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parent
BASE_SCRIPT = SRC_DIR / "49_train_layerwise_scaffold_warmstart_nobnfreeze_secure_alpha05.py"
if not BASE_SCRIPT.exists():
    raise FileNotFoundError(
        f"Base file not found: {BASE_SCRIPT}\n"
        "First create src\\52_train_layerwise_scaffold_warmstart_nobnfreeze_secure_alpha05.py"
    )

spec = importlib.util.spec_from_file_location(
    "layerwise_scaffold_warmstart_nobnfreeze_secure_alpha05",
    BASE_SCRIPT,
)

base_variant = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base_variant)


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--alpha", "1_0"] + sys.argv[1:]
    base_variant.main()
