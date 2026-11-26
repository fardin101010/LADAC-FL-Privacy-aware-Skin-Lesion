
import supplement as s
import torch
import numpy as np
import pandas as pd
import copy
import json
import time

from pathlib import Path
from types import SimpleNamespace
from sklearn.metrics import confusion_matrix, classification_report

root = Path(__file__).resolve().parents[1]
base = root / "revision_v2"
out = base / "remaining_outputs" / "final_baselines"
out.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

a = SimpleNamespace(
    rounds=30, size=112, batch=32,
    lr=0.003, alpha=0.5, clients=5,
    server_lr=0.001,
    beta1=0.9, beta2=0.99, tau=0.001
)

@torch.no_grad()
def detailed_test(model, x, y, te):
    model.eval()
    pred = []

    for v, t in s.loader(x, y, te, a.batch, False, 0):
        pred.extend(
            model(v.to(device).float())
            .argmax(1).cpu().tolist()
        )

    true = y[te].numpy()
    labels = list(range(len(s.LABELS)))

    result = s.evaluate(model, x, y, te, a, device)
    result["confusion_matrix"] = confusion_matrix(
        true, pred, labels=labels
    ).tolist()

    result["classification_report"] = classification_report(
        true, pred,
        labels=labels,
        target_names=s.LABELS,
        output_dict=True,
        zero_division=0
    )

    return result

def train(method, init, x, y, clients, va, te, seed, dest):
    s.seed_all(seed)
    model = copy.deepcopy(init).to(device)

    m = {
        n: torch.zeros_like(p)
        for n, p in model.named_parameters()
    }
    v = {
        n: torch.full_like(p, a.tau ** 2)
        for n, p in model.named_parameters()
    }

    counts = torch.bincount(
        y[np.concatenate(clients)],
        minlength=len(s.LABELS)
    ).float()

    weights = (
        counts.sum() /
        (len(s.LABELS) * counts.clamp_min(1))
    ).to(device)

    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    history = []
    best = -1
    best_state = None
    started = time.time()

    for r in range(a.rounds):
        old = {
            n: p.detach().clone()
            for n, p in model.named_parameters()
        }

        deltas = []
        steps = []

        for i, idx in enumerate(clients):
            local = copy.deepcopy(model)
            local.train()

            for mod in local.modules():
                if isinstance(mod, torch.nn.BatchNorm2d):
                    mod.eval()

            opt = torch.optim.SGD(
                local.parameters(), lr=a.lr
            )

            k = 0

            for xx, yy in s.loader(
                x, y, idx, a.batch, True,
                seed * 10000 + r * 100 + i
            ):
                opt.zero_grad()
                loss = loss_fn(
                    local(xx.to(device).float()),
                    yy.to(device)
                )
                loss.backward()
                opt.step()
                k += 1

            deltas.append({
                n: p.detach() - old[n]
                for n, p in local.named_parameters()
            })

            steps.append(k)
            del local, opt

        with torch.no_grad():
            for n, p in model.named_parameters():

                if method == "fednova":
                    update = sum(
                        d[n] / k
                        for d, k in zip(deltas, steps)
                    ) / len(clients)

                    p.add_(update * float(np.mean(steps)))

                elif method == "fedadam":
                    update = sum(
                        d[n] for d in deltas
                    ) / len(clients)

                    m[n].mul_(a.beta1).add_(
                        update, alpha=1-a.beta1
                    )

                    v[n].mul_(a.beta2).addcmul_(
                        update, update,
                        value=1-a.beta2
                    )

                    p.add_(
                        a.server_lr * m[n] /
                        (v[n].sqrt() + a.tau)
                    )

        metrics = s.evaluate(
            model, x, y, va, a, device
        )

        history.append({
            "round": r + 1,
            "local_steps": steps,
            **metrics
        })

        if metrics["macro_f1"] > best:
            best = metrics["macro_f1"]
            best_state = {
                n: p.detach().cpu().clone()
                for n, p in model.state_dict().items()
            }

        print(method, seed, r+1, metrics, flush=True)

        (dest / "history.json").write_text(
            json.dumps(history, indent=2)
        )

    model.load_state_dict(best_state)

    result = detailed_test(model, x, y, te)
    result["elapsed_seconds"] = time.time() - started
    result["best_validation_macro_f1"] = best

    result["parameter_transfers"] = (
        2 * len(clients) * a.rounds *
        sum(p.numel() for p in model.parameters())
    )

    torch.save(best_state, dest / "best.pt")

    (dest / "test.json").write_text(
        json.dumps(result, indent=2)
    )

for dataset in ["ham", "pad"]:

    if dataset == "ham":
        s.LABELS = [
            "akiec", "bcc", "bkl", "df",
            "mel", "nv", "vasc"
        ]

        df = pd.read_csv(
            root / "data" / "metadata" /
            "HAM10000_metadata_clean.csv"
        )
        tr, va, te = s.split(df)
        cache = base / "outputs"

    else:
        df = s.pad_metadata(
            root / "data" / "PAD-UFES-20"
        )
        s.LABELS = sorted(df.dx.unique())
        tr, va, te = s.pad_split(df)
        cache = base / "supplementary_outputs" / "pad"

    y = torch.tensor(
        df.dx.map({
            n: i for i, n in enumerate(s.LABELS)
        }).to_numpy(),
        dtype=torch.long
    )

    x, backbone = s.cache_features(
        df, root, cache, a.size, device, a.batch
    )

    for seed in [42, 43, 44]:
        s.seed_all(seed)
        init = s.head(backbone)

        if dataset == "ham":
            clients = s.partition(
                df, tr, a.clients, a.alpha, seed
            )
        else:
            clients = s.pad_partition(
                df, tr, a.clients, a.alpha, seed
            )

        for method in ["fednova", "fedadam"]:
            dest = out / dataset / f"{method}_s{seed}"
            dest.mkdir(parents=True, exist_ok=True)

            if (dest / "test.json").exists():
                continue

            config = {
                **vars(a),
                "dataset": dataset,
                "method": method,
                "seed": seed,
                "weighted": True,
                "aggregation": "uniform",
                "client_sizes": list(map(len, clients)),
                "split_sizes": [
                    len(tr), len(va), len(te)
                ],
                "labels": s.LABELS
            }

            (dest / "config.json").write_text(
                json.dumps(config, indent=2)
            )

            train(
                method, init, x, y, clients,
                va, te, seed, dest
            )

print("Final baseline experiments completed.")
