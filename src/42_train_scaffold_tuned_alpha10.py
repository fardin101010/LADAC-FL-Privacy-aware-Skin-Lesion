from pathlib import Path
import importlib.util


BASE_SCRIPT = Path(__file__).resolve().parent / "40_train_scaffold_tuned_alpha05.py"

if not BASE_SCRIPT.exists():
    raise FileNotFoundError(
        f"Base script not found: {BASE_SCRIPT}\n"
        "Make sure 40_train_scaffold_tuned_alpha05.py exists in the src folder."
    )

spec = importlib.util.spec_from_file_location("scaffold_base_alpha05", BASE_SCRIPT)
scaffold_base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scaffold_base)


# ============================================================
# Alpha 1.0 settings
# ============================================================

scaffold_base.ALPHA_DIR_NAME = "alpha_1_0"
scaffold_base.EXPERIMENT_NAME = "scaffold_tuned_alpha10_lr1e-4_ep1_sgd"

scaffold_base.CLIENTS_DIR = (
    scaffold_base.PROJECT_ROOT
    / "data"
    / "clients_5"
    / scaffold_base.ALPHA_DIR_NAME
)

scaffold_base.RESULT_DIR = (
    scaffold_base.PROJECT_ROOT
    / "outputs"
    / "results"
    / scaffold_base.EXPERIMENT_NAME
)

scaffold_base.CKPT_DIR = (
    scaffold_base.PROJECT_ROOT
    / "outputs"
    / "checkpoints"
    / scaffold_base.EXPERIMENT_NAME
)

scaffold_base.RESULT_DIR.mkdir(parents=True, exist_ok=True)
scaffold_base.CKPT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Same successful tuned SCAFFOLD settings
# ============================================================

scaffold_base.NUM_ROUNDS = 10
scaffold_base.LOCAL_EPOCHS = 1
scaffold_base.LOCAL_LR = 1e-4
scaffold_base.SERVER_LR = 1.0
scaffold_base.BATCH_SIZE = 32
scaffold_base.WEIGHT_DECAY = 1e-4
scaffold_base.USE_CLASS_WEIGHTS = True
scaffold_base.USE_CENTRALIZED_INIT = True

# IMPORTANT FIX FOR WINDOWS
# Prevents PicklingError from DataLoader multiprocessing.
scaffold_base.NUM_WORKERS = 0


if __name__ == "__main__":
    scaffold_base.main()