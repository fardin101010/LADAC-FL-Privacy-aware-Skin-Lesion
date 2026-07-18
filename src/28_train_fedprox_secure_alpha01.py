from secure_fedprox_core import train_fedprox_secure

if __name__ == "__main__":
    train_fedprox_secure(
        alpha_tag="0_1",
        run_name="fedprox_secure_alpha01",
        display_name="FedProx + DP + ENC | alpha=0.1",
        fedprox_mu=0.01,
    )