from secure_fedprox_core import train_fedprox_secure

if __name__ == "__main__":
    train_fedprox_secure(
        alpha_tag="1_0",
        run_name="fedprox_secure_alpha10",
        display_name="FedProx + DP + ENC | alpha=1.0",
        fedprox_mu=0.01,
    )