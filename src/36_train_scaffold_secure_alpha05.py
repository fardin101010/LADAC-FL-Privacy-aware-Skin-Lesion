from secure_scaffold_core import train_scaffold_secure

if __name__ == "__main__":
    train_scaffold_secure(
        alpha_tag="0_5",
        run_name="scaffold_secure_alpha05",
        display_name="SCAFFOLD + DP + ENC | alpha=0.5",
    )