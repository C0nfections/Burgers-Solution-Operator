import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from operator_baselines import refit_selected_and_predict, relative_l2_per_function
from operator_deeponet import DeepONet, predict
from operator_pca_mlp import predict_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    results = root / "results"
    deep_dir = results / "deeponet"
    mlp_dir = results / "pca_mlp"

    with np.load(root / "data" / "train.npz") as data:
        X_train = data["X"]
        Y_train = data["Y"]
        train_ids = data["sample_id"]

    split = "test_locked" if args.test else "validation"
    with np.load(root / "data" / f"{split}.npz") as data:
        X_eval = data["X"]
        Y_eval = data["Y"]
        x_grid = data["x"]
        sample_ids = data["sample_id"]

    settings = pd.read_csv(deep_dir / "validation_details.csv")
    settings = settings[settings["model"].isin(["PCR", "ridge-PCR"])]
    row_by_id = {sample_id: row for row, sample_id in enumerate(train_ids)}
    error_rows = []

    for (n_train, seed), choices in settings.groupby(["n_train", "seed"]):
        tag = f"N{n_train}_seed{seed}"
        deep_path = deep_dir / "checkpoints" / f"{tag}.pt"
        mlp_path = mlp_dir / "checkpoints" / f"{tag}.pt"

        checkpoint = torch.load(deep_path, map_location="cpu", weights_only=True)
        model = DeepONet(
            checkpoint["n_sensors"], checkpoint["width"], checkpoint["latent_dim"]
        )
        model.load_state_dict(checkpoint["state_dict"])

        with torch.no_grad():
            predictions = {
                "DeepONet": predict(
                    model, X_eval, x_grid,
                    checkpoint["x_scale"], checkpoint["y_scale"],
                ),
                "PCA-MLP": predict_checkpoint(mlp_path, X_eval),
            }

        # Refit the two linear models on this run's original training subset.
        rows = [row_by_id[sample_id] for sample_id in checkpoint["train_ids"]]
        for choice in choices.itertuples(index=False):
            selected = {
                "model": choice.model,
                "r_input": int(choice.r_input),
                "r_output": int(choice.r_output),
                "alpha": choice.alpha,
            }
            predictions[choice.model] = refit_selected_and_predict(
                X_train[rows], Y_train[rows], X_eval, selected
            )

        for name, predicted in predictions.items():
            if not args.test:
                saved_dir = mlp_dir if name == "PCA-MLP" else deep_dir
                with np.load(saved_dir / f"{tag}_validation.npz") as saved:
                    np.testing.assert_array_equal(sample_ids, saved["sample_id"])
                    np.testing.assert_allclose(
                        predicted, saved[name], rtol=1e-4, atol=1e-5,
                        err_msg=f"{tag}: {name}",
                    )
                continue

            errors = relative_l2_per_function(predicted, Y_eval)
            for sample_id, error in zip(sample_ids, errors):
                error_rows.append({
                    "n_train": n_train,
                    "seed": seed,
                    "model": name,
                    "sample_id": sample_id,
                    "error": error,
                })

    if args.test:
        output = results / "test_per_function.csv"
        pd.DataFrame(error_rows).to_csv(output, index=False)
        print(f"Saved {len(error_rows)} test errors to {output}")
    else:
        print("Validation check passed.")


if __name__ == "__main__":
    main()
