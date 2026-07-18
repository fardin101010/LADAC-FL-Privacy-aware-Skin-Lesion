from secure_scaffold_core import train_scaffold_secure

if __name__ == "__main__":
    train_scaffold_secure(
        alpha_tag="1_0",
        run_name="scaffold_secure_alpha10",
        display_name="SCAFFOLD + DP + ENC | alpha=1.0",
    )