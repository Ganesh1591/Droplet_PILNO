def save_all_timesteps_csv_6models(
    trained_models,
    trained_scalers,
    original_input,
    original_output,
    save_folder="All_6Model_Predictions"
):
    """
    Saves CSV for each timestep:
    Includes CFD + predictions of ALL models (6 models)

    Models supported:
    UNet, UNetAM, DeepONet, UNetPINNs, LNO, PILON
    """

    import os
    import numpy as np
    import pandas as pd
    import tensorflow as tf

    # ------------------------------------------------------------------ #
    #  Create main folder
    # ------------------------------------------------------------------ #
    os.makedirs(save_folder, exist_ok=True)

    # Optional: create subfolders per model
    for model_name in trained_models.keys():
        os.makedirs(os.path.join(save_folder, model_name), exist_ok=True)

    # ------------------------------------------------------------------ #
    #  Unique timesteps
    # ------------------------------------------------------------------ #
    time_levels = np.unique(original_input[:, 2])
    print(f"🔍 Found {len(time_levels)} timesteps")

    labels = ['U', 'V', 'P', 'PHI']   # UPDATED

    # ------------------------------------------------------------------ #
    #  Loop over timesteps
    # ------------------------------------------------------------------ #
    for t in time_levels:

        print(f"\n⏳ Processing timestep: {t}")

        mask  = original_input[:, 2] == t
        xyt_t = original_input[mask]
        out_t = original_output[mask]

        if xyt_t.shape[0] == 0:
            continue

        # ------------------------------------------------------------------ #
        #  Store predictions
        # ------------------------------------------------------------------ #
        preds = {}

        for model_name, model in trained_models.items():

            print(f"   ▶ Predicting: {model_name}")

            x_sc, y_sc = trained_scalers[model_name]

            xyt_norm = x_sc.transform(xyt_t).astype(np.float32)

            yhat_norm = model(
                tf.convert_to_tensor(xyt_norm, dtype=tf.float32),
                training=False
            ).numpy()

            yhat_norm = np.squeeze(yhat_norm)

            if yhat_norm.ndim == 1:
                yhat_norm = yhat_norm[:, None]

            y_pred = y_sc.inverse_transform(
                yhat_norm.reshape(-1, yhat_norm.shape[-1])
            )

            preds[model_name] = y_pred

        # ------------------------------------------------------------------ #
        #  Build DataFrame (GLOBAL CSV)
        # ------------------------------------------------------------------ #
        df = pd.DataFrame({
            'T': t,
            'X': xyt_t[:, 0],
            'Y': xyt_t[:, 1],
        })

        # CFD (true)
        for i, lab in enumerate(labels):
            df[f"{lab}_true"] = out_t[:, i]

        # Predictions
        for model_name, yhat in preds.items():
            clean = model_name.replace(' ', '_').replace('-', '_')

            for k, lab in enumerate(labels):
                df[f"{lab}_pred_{clean}"] = yhat[:, k]

        # ------------------------------------------------------------------ #
        #  Save combined CSV
        # ------------------------------------------------------------------ #
        combined_file = os.path.join(
            save_folder, f"timestep_{int(t)}.csv"
        )
        df.to_csv(combined_file, index=False)

        # ------------------------------------------------------------------ #
        #  Save individual model CSVs (optional but VERY useful)
        # ------------------------------------------------------------------ #
        for model_name, yhat in preds.items():

            df_model = pd.DataFrame({
                'T': t,
                'X': xyt_t[:, 0],
                'Y': xyt_t[:, 1],
            })

            for i, lab in enumerate(labels):
                df_model[f"{lab}_true"] = out_t[:, i]
                df_model[f"{lab}_pred"] = yhat[:, i]

            model_file = os.path.join(
                save_folder,
                model_name,
                f"{model_name}_timestep_{int(t)}.csv"
            )

            df_model.to_csv(model_file, index=False)

        print(f"   ✅ Saved timestep {t}")

    print(f"\n🎉 ALL timesteps saved in: {save_folder}")


save_all_timesteps_csv_6models(
    trained_models  = trained_models,
    trained_scalers = trained_scalers,
    original_input  = xyt_raw,     # IMPORTANT: use RAW (not normalized)
    original_output = out_raw,
    save_folder     = "All_6Model_Predictions"
)