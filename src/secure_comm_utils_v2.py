import copy
import hashlib
import io
import torch
from cryptography.fernet import Fernet


def generate_key():
    return Fernet.generate_key()


def _to_cpu_state_dict(state_dict):
    cpu_state = {}
    for k, v in state_dict.items():
        if torch.is_tensor(v):
            cpu_state[k] = v.detach().cpu()
        else:
            cpu_state[k] = copy.deepcopy(v)
    return cpu_state


def serialize_state_dict(state_dict):
    buffer = io.BytesIO()
    torch.save(_to_cpu_state_dict(state_dict), buffer)
    return buffer.getvalue()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def encrypt_state_dict(state_dict, key):
    raw_bytes = serialize_state_dict(state_dict)
    encrypted = Fernet(key).encrypt(raw_bytes)
    return encrypted


def decrypt_state_dict(encrypted_bytes, key, map_location="cpu"):
    raw_bytes = Fernet(key).decrypt(encrypted_bytes)
    buffer = io.BytesIO(raw_bytes)
    return torch.load(buffer, map_location=map_location)


def encrypted_payload_metadata(state_dict, encrypted_bytes):
    raw_bytes = serialize_state_dict(state_dict)
    return {
        "plaintext_num_bytes": len(raw_bytes),
        "ciphertext_num_bytes": len(encrypted_bytes),
        "plaintext_sha256": sha256_bytes(raw_bytes),
        "ciphertext_sha256": sha256_bytes(encrypted_bytes),
    }