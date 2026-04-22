# ============================================================
# STEP 1: METRIC DEFINITIONS
# ============================================================

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def compute_metrics(y_true, y_pred):
    """
    Computes all required metrics
    """

    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)

    # Normalized RMSE (range-based)
    denom = (np.max(y_true) - np.min(y_true)) + 1e-12
    nrmse = rmse / denom

    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "NRMSE": nrmse,
        "R2": r2
    }


# ============================================================
# STEP 2: SAVE METRICS PER TIMESTEP FOR ALL MODELS
# ============================================================

def save_metrics_all_timesteps(
    models_dict,
    original_input,
    original_output,
    save_folder="Metrics_All_Models"
):

    import os
    import numpy as np
    import pandas as pd
    import tensorflow as tf

    os.makedirs(save_folder, exist_ok=True)

    time_levels = np.unique(original_input[:, 2])
    print(f"🔍 Found {len(time_levels)} timesteps")

    labels = ['U', 'V', 'W', 'PHI']

    # -------------------------------------------------------- #
    # LOOP OVER TIMESTEPS
    # -------------------------------------------------------- #
    for t in time_levels:

        print(f"\n⏳ Processing timestep: {t}")

        mask  = original_input[:, 2] == t
        xyt_t = original_input[mask]
        out_t = original_output[mask]

        if xyt_t.shape[0] == 0:
            continue

        rows = []

        # ---------------------------------------------------- #
        # LOOP OVER MODELS
        # ---------------------------------------------------- #
        for name, (model, x_sc, y_sc) in models_dict.items():

            # Normalize input
            xyt_norm = x_sc.transform(xyt_t).astype(np.float32)

            # Predict
            yhat_norm = model(
                tf.convert_to_tensor(xyt_norm, dtype=tf.float32)
            ).numpy()

            yhat_norm = np.squeeze(yhat_norm)

            if yhat_norm.ndim == 1:
                yhat_norm = yhat_norm[:, None]

            y_pred = y_sc.inverse_transform(
                yhat_norm.reshape(-1, yhat_norm.shape[-1])
            )

            # ------------------------------------------------ #
            # METRICS PER VARIABLE
            # ------------------------------------------------ #
            for i, var in enumerate(labels):

                y_true = out_t[:, i]
                yp     = y_pred[:, i]

                metrics = compute_metrics(y_true, yp)

                row = {
                    "Timestep": t,
                    "Model": name,
                    "Variable": var,
                    **metrics
                }

                rows.append(row)

        # ---------------------------------------------------- #
        # SAVE PER TIMESTEP CSV
        # ---------------------------------------------------- #
        df_t = pd.DataFrame(rows)

        filename = os.path.join(save_folder, f"metrics_timestep_{int(t)}.csv")
        df_t.to_csv(filename, index=False)

        print(f"   ✅ Saved: {filename}")

    print(f"\n🎉 All timestep metrics saved in: {save_folder}")

# ============================================================
# STEP 3: SAVE COMBINED METRICS CSV
# ============================================================

def save_combined_metrics(
    metrics_folder="Metrics_All_Models",
    output_file="ALL_MODELS_ALL_TIMESTEPS_METRICS.csv"
):

    import os
    import pandas as pd

    all_files = [
        os.path.join(metrics_folder, f)
        for f in os.listdir(metrics_folder)
        if f.endswith(".csv")
    ]

    df_all = pd.concat([pd.read_csv(f) for f in all_files],
                       ignore_index=True)

    df_all.to_csv(output_file, index=False)

    print(f"✅ Combined metrics saved: {output_file}")


# ============================================================
# STEP 4: EXECUTION
# ============================================================

models_dict = {
    "UNet": (trained_models["UNet"], *trained_scalers["UNet"]),
    "UNetAM": (trained_models["UNetAM"], *trained_scalers["UNetAM"]),
    "DeepONet": (trained_models["DeepONet"], *trained_scalers["DeepONet"]),
    "UNetPINNs": (trained_models["UNetPINNs"], *trained_scalers["UNetPINNs"]),
    "LNO": (trained_models["LNO"], *trained_scalers["LNO"]),
    "PILON": (trained_models["PILON"], *trained_scalers["PILON"]),
}

# ---- Save per timestep ----
save_metrics_all_timesteps(
    models_dict,
    original_input=xyt_raw,
    original_output=out_raw,
    save_folder="Metrics_6Models"
)

# ---- Save combined ----
save_combined_metrics(
    metrics_folder="Metrics_6Models",
    output_file="FINAL_METRICS_6MODELS.csv"
)