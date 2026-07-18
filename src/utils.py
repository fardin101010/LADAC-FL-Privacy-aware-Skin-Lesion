# import os
# import yaml
# import random
# import numpy as np
# import torch


# def load_config(config_path=None):
#     if config_path is None:
#         project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
#         config_path = os.path.join(project_root, "configs", "config.yaml")

#     with open(config_path, "r", encoding="utf-8") as f:
#         return yaml.safe_load(f)


# def set_seed(seed=42):
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)


# def get_device():
#     return "cuda" if torch.cuda.is_available() else "cpu"


# def ensure_dir(path):
#     os.makedirs(path, exist_ok=True)

import os
import yaml
import json
import random
import numpy as np
import torch


def load_config(config_path=None):
    if config_path is None:
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        config_path = os.path.join(project_root, "configs", "config.yaml")

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_class_map(class_map_path=None):
    if class_map_path is None:
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        class_map_path = os.path.join(project_root, "configs", "class_map.yaml")

    with open(class_map_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(data, path):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)