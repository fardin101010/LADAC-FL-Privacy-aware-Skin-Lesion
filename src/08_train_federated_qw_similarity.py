import os
import json
import argparse
import statistics
import torch

from utils import load_config, get_device, set_seed, ensure_dir
from model import build_model
from client import FLClient
from server import FLServer


def save_json(data, path):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, required=True, choices=[0.1, 0.5, 1.0],
                        help="Dirichlet alpha: 0.1, 0.5, 1.0")
    args = parser.parse_args()

    set_seed(42)
    cfg = load_config()
    device = get_device()

    alpha = args.alpha
    alpha_tag = str(alpha).replace(".", "_")

    clients_root = cfg["paths"]["clients_root"]
    num_clients = cfg["federated"]["num_clients"]
    rounds = cfg["federated"]["rounds"]

    alpha_dir = os.path.join(clients_root, f"alpha_{alpha_tag}")
    ckpt_dir = cfg["paths"]["checkpoints"]
    results_dir = cfg["paths"]["results"]

    ensure_dir(ckpt_dir)
    ensure_dir(results_dir)

    print(f"Using alpha = {alpha}")
    print(f"Loading clients from: {alpha_dir}")

    def model_fn():
        return build_model(cfg["training"]["model_name"], cfg["data"]["num_classes"])

    global_model = model_fn().to(device)
    server = FLServer(global_model, aggregation_type="quality_similarity")

    clients = []
    for i in range(1, num_clients + 1):
        train_csv = os.path.join(alpha_dir, f"client_{i}_train.csv")
        val_csv = os.path.join(alpha_dir, f"client_{i}_val.csv")

        if not os.path.exists(train_csv):
            raise FileNotFoundError(f"Missing train file: {train_csv}")
        if not os.path.exists(val_csv):
            raise FileNotFoundError(f"Missing val file: {val_csv}")

        clients.append(FLClient(i, train_csv, val_csv, model_fn, cfg, device))

    history = []

    for rnd in range(rounds):
        print(f"\n=== Round {rnd + 1}/{rounds} [Quality + Similarity | alpha={alpha}] ===")
        global_state = global_model.state_dict()

        updates = []
        for client in clients:
            update = client.train(global_state)
            updates.append(update)
            print(
                f"Client {client.client_id}: "
                f"samples={update['num_samples']}, "
                f"train_acc={update['train_accuracy']:.4f}, "
                f"val_acc={update['val_accuracy']:.4f}, "
                f"quality={update['quality_score']:.4f}, "
                f"sim={update['similarity_score']:.4f}"
            )

        server.aggregate(updates)

        round_info = {
            "round": rnd + 1,
            "aggregation": "quality_similarity",
            "alpha": alpha,
            "mean_train_accuracy": float(statistics.mean(u["train_accuracy"] for u in updates)),
            "mean_val_accuracy": float(statistics.mean(u["val_accuracy"] for u in updates)),
            "mean_quality_score": float(statistics.mean(u["quality_score"] for u in updates)),
            "mean_similarity": float(statistics.mean(u["similarity_score"] for u in updates)),
            "total_samples": int(sum(u["num_samples"] for u in updates)),
            "clients": [
                {
                    "client_id": c.client_id,
                    "num_samples": u["num_samples"],
                    "train_loss": u["train_loss"],
                    "train_accuracy": u["train_accuracy"],
                    "val_loss": u["val_loss"],
                    "val_accuracy": u["val_accuracy"],
                    "val_macro_f1": u["val_macro_f1"],
                    "val_weighted_f1": u["val_weighted_f1"],
                    "quality_score": u["quality_score"],
                    "similarity_score": u["similarity_score"],
                }
                for c, u in zip(clients, updates)
            ]
        }
        history.append(round_info)

        print(
            f"Round Summary -> "
            f"mean_val_acc={round_info['mean_val_accuracy']:.4f}, "
            f"mean_quality={round_info['mean_quality_score']:.4f}, "
            f"mean_similarity={round_info['mean_similarity']:.4f}"
        )

    ckpt_path = os.path.join(ckpt_dir, f"best_federated_similarity_alpha_{alpha_tag}.pth")
    torch.save(global_model.state_dict(), ckpt_path)

    history_path = os.path.join(results_dir, f"history_similarity_alpha_{alpha_tag}.json")
    save_json(history, history_path)

    print(f"\nSaved checkpoint: {ckpt_path}")
    print(f"Saved history: {history_path}")


if __name__ == "__main__":
    main()