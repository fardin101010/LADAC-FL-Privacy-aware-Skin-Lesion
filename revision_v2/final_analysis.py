
import supplement as s
import torch
import pandas as pd
import numpy as np
import json
from pathlib import Path
from types import SimpleNamespace
from sklearn.metrics import classification_report, confusion_matrix

root = Path(__file__).resolve().parents[1]
base = root / "revision_v2"
out = base / "final_analysis"
out.mkdir(exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

a = SimpleNamespace(batch=32, size=112)
results = []

for dataset in ["ham", "pad"]:

    if dataset == "ham":
        s.LABELS = [
            "akiec", "bcc", "bkl", "df",
            "mel", "nv", "vasc"
        ]
        df = pd.read_csv(
            root / "data/metadata/HAM10000_metadata_clean.csv"
        )
        tr, va, te = s.split(df)
        cache = base / "outputs"
        folders = [base / "outputs"]

    else:
        df = s.pad_metadata(root / "data/PAD-UFES-20")
        s.LABELS = sorted(df.dx.unique())
        tr, va, te = s.pad_split(df)
        cache = base / "supplementary_outputs/pad"
        folders = [cache]

    y = torch.tensor(
        df.dx.map({
            n: i for i, n in enumerate(s.LABELS)
        }).to_numpy(), dtype=torch.long
    )

    x, backbone = s.cache_features(
        df, root, cache, 112, device, 32
    )

    folders += [
        base / "remaining_outputs/advanced" / dataset,
        base / "remaining_outputs/final_baselines" / dataset
    ]

    for folder in folders:
        for checkpoint in folder.rglob("best.pt"):

            config_path = checkpoint.parent / "config.json"
            test_path = checkpoint.parent / "test.json"

            if not config_path.exists() or not test_path.exists():
                continue

            cfg = json.loads(config_path.read_text())

            if (
                cfg.get("rounds") != 30
                or cfg.get("alpha") != 0.5
                or cfg.get("clients") != 5
                or cfg.get("seed") not in [42, 43, 44]
                or not cfg.get("weighted", False)
            ):
                continue

            model = s.head(backbone).to(device)
            model.load_state_dict(
                torch.load(
                    checkpoint,
                    map_location=device,
                    weights_only=True
                )
            )
            model.eval()

            pred = []
            with torch.no_grad():
                for xx, yy in s.loader(
                    x, y, te, 32, False, 0
                ):
                    pred.extend(
                        model(xx.to(device).float())
                        .argmax(1).cpu().tolist()
                    )

            true = y[te].numpy()
            labels = list(range(len(s.LABELS)))

            report = classification_report(
                true, pred,
                labels=labels,
                target_names=s.LABELS,
                output_dict=True,
                zero_division=0
            )

            previous = json.loads(test_path.read_text())
            current_f1 = report["macro avg"]["f1-score"]

            result = {
                "dataset": dataset,
                "method": cfg["method"],
                "seed": cfg["seed"],
                "checkpoint": str(checkpoint.relative_to(base)),
                "saved_test": previous,
                "macro_f1": current_f1,
                "f1_difference": current_f1 - previous["macro_f1"],
                "accuracy": report["accuracy"],
                "classification_report": report,
                "confusion_matrix": confusion_matrix(
                    true, pred, labels=labels
                ).tolist(),
                "trainable_parameters": sum(
                    p.numel() for p in model.parameters()
                )
            }

            results.append(result)
            print(dataset, cfg["method"], cfg["seed"], current_f1)

            (out / "evaluation.json").write_text(
                json.dumps(results, indent=2)
            )

summary = pd.DataFrame([
    {
        "dataset": r["dataset"],
        "method": r["method"],
        "seed": r["seed"],
        "accuracy": r["accuracy"],
        "macro_f1": r["macro_f1"],
        "f1_difference": r["f1_difference"]
    }
    for r in results
])

summary.to_csv(out / "summary.csv", index=False)

print("Completed:", len(results))
print("Results saved:", out)
