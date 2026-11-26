
import supplement as s
import numpy as np
import torch
import pandas as pd
import json
from pathlib import Path
from types import SimpleNamespace

root = Path(__file__).resolve().parents[1]
out = root / "revision_v2" / "remaining_outputs" / "balance"
out.mkdir(parents=True, exist_ok=True)

a = SimpleNamespace(
    rounds=30, size=112, batch=32,
    lr=0.003, alpha=0.1, clients=5,
    mu=0.01, weighted=True,
    final_test=True, live_bn=False,
    equal_steps=False, sample_weighted=False
)

df = pd.read_csv(
    root / "data" / "metadata" /
    "HAM10000_metadata_clean.csv"
)

tr, va, te = s.split(df)

y = torch.tensor(
    df.dx.map({
        n: i for i, n in enumerate(s.LABELS)
    }).to_numpy(), dtype=torch.long
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

x, backbone = s.cache_features(
    df, root, root / "revision_v2" / "outputs",
    a.size, device, a.batch
)

def balanced_partition(seed):
    rng = np.random.default_rng(seed)
    groups = df.iloc[tr].groupby("lesion_id").indices

    units = [tr[v] for v in groups.values()]
    rng.shuffle(units)
    units.sort(key=len, reverse=True)

    bins = [[] for _ in range(a.clients)]
    counts = np.zeros(a.clients, dtype=int)

    for unit in units:
        j = int(np.argmin(counts))
        bins[j].extend(unit.tolist())
        counts[j] += len(unit)

    clients = [np.array(b, dtype=int) for b in bins]

    assert np.array_equal(
        np.sort(np.concatenate(clients)), np.sort(tr)
    )
    return clients

for seed in [42, 43, 44]:
    s.seed_all(seed)
    init = s.head(backbone)
    clients = balanced_partition(seed)

    print("Balanced client sizes:", list(map(len, clients)))

    for method in ["scaffold", "adaptive"]:
        dest = out / f"{method}_balanced_s{seed}"
        dest.mkdir(exist_ok=True)

        if (dest / "test.json").exists():
            print("Skipping:", dest.name)
            continue

        config = {
            **vars(a),
            "seed": seed,
            "method": method,
            "partition": "balanced_lesion_groups",
            "client_sizes": list(map(len, clients))
        }

        (dest / "config.json").write_text(
            json.dumps(config, indent=2)
        )

        s.run(
            method, init, x, y, clients,
            va, te, a, seed, device, dest
        )

print("Balanced-client experiments completed.")
