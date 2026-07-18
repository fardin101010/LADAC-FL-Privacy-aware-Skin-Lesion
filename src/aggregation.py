import copy
import torch


def _normalize(weights):
    s = sum(weights)
    if s <= 0:
        return [1.0 / len(weights)] * len(weights)
    return [w / s for w in weights]


def _weighted_average_state_dict(updates, coeffs):
    new_state = copy.deepcopy(updates[0]["weights"])

    for k in new_state.keys():
        if torch.is_floating_point(new_state[k]):
            new_state[k] = torch.zeros_like(new_state[k], dtype=new_state[k].dtype)
        else:
            new_state[k] = updates[0]["weights"][k].clone()

    for k in new_state.keys():
        if not torch.is_floating_point(new_state[k]):
            continue

        for coeff, upd in zip(coeffs, updates):
            local_state = upd["weights"]
            new_state[k] += local_state[k] * coeff

    return new_state


def fedavg(updates):
    coeffs = [float(upd["num_samples"]) for upd in updates]
    coeffs = _normalize(coeffs)
    return _weighted_average_state_dict(updates, coeffs)


def quality_weighted_fedavg(updates):
    raw = []
    for upd in updates:
        n = float(upd.get("num_samples", 1.0))
        q = float(upd.get("val_macro_f1", upd.get("quality_score", 0.0)))
        raw.append(n * max(q, 1e-8))

    coeffs = _normalize(raw)
    return _weighted_average_state_dict(updates, coeffs)


def quality_similarity_weighted_fedavg(updates):
    raw = []
    for upd in updates:
        n = float(upd.get("num_samples", 1.0))
        q = float(upd.get("val_macro_f1", upd.get("quality_score", 0.0)))
        s = float(upd.get("similarity", upd.get("similarity_score", 1.0)))
        raw.append(n * max(q, 1e-8) * max(s, 1e-8))

    coeffs = _normalize(raw)
    return _weighted_average_state_dict(updates, coeffs)