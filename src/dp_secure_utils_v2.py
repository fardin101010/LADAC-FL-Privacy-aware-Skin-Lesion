import copy
import math
import torch


def _iter_float_tensors(state_dict):
    for k, v in state_dict.items():
        if torch.is_tensor(v) and torch.is_floating_point(v):
            yield k, v


def state_dict_subtract(state_a, state_b):
    delta = copy.deepcopy(state_a)
    for k, v in delta.items():
        if torch.is_tensor(v) and torch.is_floating_point(v):
            delta[k] = state_a[k].detach().clone() - state_b[k].detach().clone()
        else:
            delta[k] = copy.deepcopy(state_a[k])
    return delta


def state_dict_add(state_a, state_b):
    out = copy.deepcopy(state_a)
    for k, v in out.items():
        if torch.is_tensor(v) and torch.is_floating_point(v):
            out[k] = state_a[k].detach().clone() + state_b[k].detach().clone()
        else:
            out[k] = copy.deepcopy(state_a[k])
    return out


def compute_state_norm(state_dict):
    sq_sum = 0.0
    for _, v in _iter_float_tensors(state_dict):
        sq_sum += torch.sum(v.detach().float() ** 2).item()
    return float(math.sqrt(max(sq_sum, 0.0)))


def clip_state_dict(state_dict, max_norm=1.0):
    total_norm = compute_state_norm(state_dict)
    clip_coef = min(1.0, max_norm / (total_norm + 1e-12)) if max_norm > 0 else 1.0

    clipped = copy.deepcopy(state_dict)
    if clip_coef < 1.0:
        for k, v in _iter_float_tensors(clipped):
            clipped[k] = v * clip_coef

    return clipped, float(total_norm), float(clip_coef)


def add_gaussian_noise(state_dict, noise_multiplier=0.0, max_norm=1.0):
    noisy = copy.deepcopy(state_dict)

    if noise_multiplier <= 0 or max_norm <= 0:
        return noisy, 0.0

    std = float(noise_multiplier) * float(max_norm)
    for k, v in _iter_float_tensors(noisy):
        noise = torch.normal(
            mean=0.0,
            std=std,
            size=v.shape,
            device=v.device,
            dtype=v.dtype
        )
        noisy[k] = v + noise

    return noisy, float(std)


def apply_dp_to_update(local_state, global_state, max_norm=1.0, noise_multiplier=0.0):
    """
    Correct FL-DP behavior:
    1) compute update delta = local_state - global_state
    2) clip the delta
    3) add Gaussian noise to the clipped delta
    4) reconstruct protected state = global_state + protected_delta
    """
    raw_delta = state_dict_subtract(local_state, global_state)

    clipped_delta, original_norm, clip_coef = clip_state_dict(
        raw_delta,
        max_norm=max_norm
    )

    noisy_delta, noise_std = add_gaussian_noise(
        clipped_delta,
        noise_multiplier=noise_multiplier,
        max_norm=max_norm
    )

    protected_state = state_dict_add(global_state, noisy_delta)

    return {
        "state_dict": protected_state,
        "delta_state_dict": noisy_delta,
        "original_norm": float(original_norm),
        "clip_coef": float(clip_coef),
        "noise_std": float(noise_std),
    }


def apply_dp(local_state, global_state, max_norm=1.0, noise_multiplier=0.0):
    return apply_dp_to_update(
        local_state=local_state,
        global_state=global_state,
        max_norm=max_norm,
        noise_multiplier=noise_multiplier,
    )