# =============================================================================
#  GENERATE SEPARATE DASHBOARDS FOR EACH VARIABLE AT ALL 4 TIMESTEPS
# =============================================================================

def build_single_variable_all_timesteps_dashboard(
    models_dict,
    scalers_dict,
    xyt_raw,
    out_raw,
    variable_label,  # "U", "V", "P", or "PHI"
    time_indexes,
    time_mapping=None,
    levels_cf=100,
    save_dir="dashboard_output",
    dpi=220,
):
    """
    Build a dashboard for a SINGLE variable across ALL timesteps.
    Layout: 4 rows (one per timestep) × (1 CFD + n_models) columns
    """
    os.makedirs(save_dir, exist_ok=True)

    var_idx = LABELS.index(variable_label)
    cfg = FIELD_CFG[variable_label]
    field_disp = cfg["disp"]
    field_cmap = cfg["cmap"]
    field_col = cfg["color"]

    print(f"\n{'='*80}")
    print(f"  Building dashboard for variable: {variable_label} ({field_disp})")
    print(f"  Timesteps: {time_indexes}")
    print(f"{'='*80}")

    # Collect all inference data for all timesteps
    all_data = {}
    available_models = set(MODEL_NAMES)

    for tidx in time_indexes:
        print(f"\n  [Time idx {tidx}] Running inference ...")
        base_df, X, Y, out_true, preds, stats, disp_str = _run_all_inference(
            models_dict=models_dict,
            scalers_dict=scalers_dict,
            xyt_raw=xyt_raw,
            out_raw=out_raw,
            single_time_idx=tidx,
            time_mapping=time_mapping,
        )
        all_data[tidx] = {
            "base_df": base_df,
            "X": X,
            "Y": Y,
            "out_true": out_true,
            "preds": preds,
            "stats": stats,
            "disp_str": disp_str,
        }
        available_models &= set(preds.keys())

    available_models = sorted(list(available_models))
    n_models = len(available_models)
    n_timesteps = len(time_indexes)

    if n_models == 0:
        raise RuntimeError("No models available across all timesteps")

    # ── Figure sizing ──────────────────────────────────────────────────────────
    N_COLS = 1 + n_models  # CFD + models
    cell_w = 3.1
    fig_w = N_COLS * cell_w + 1.0
    fig_h = n_timesteps * 3.0 + 2.5

    print(f"\n  Rendering figure ({fig_w:.1f} x {fig_h:.1f} in) ...")

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=LIGHT_BG)
    fig.patch.set_facecolor(LIGHT_BG)

    # ── Master GridSpec ────────────────────────────────────────────────────────
    master_gs = gridspec.GridSpec(
        n_timesteps,
        1,
        figure=fig,
        height_ratios=[1.0] * n_timesteps,
        hspace=0.45,
        top=0.94,
        bottom=0.05,
        left=0.065,
        right=0.988,
    )

    # ── Per-timestep rows ──────────────────────────────────────────────────────
    for ts_idx, tidx in enumerate(time_indexes):
        data = all_data[tidx]
        base_df = data["base_df"]
        X = data["X"]
        Y = data["Y"]
        out_true = data["out_true"]
        preds = data["preds"]
        stats = data["stats"]
        disp_str = data["disp_str"]

        # Pivot true field
        Z_true = _pivot(base_df, f"{variable_label}_true")
        vmin = np.nanpercentile(Z_true, 2)
        vmax = np.nanpercentile(Z_true, 98)

        # Global error max (shared scale across all models for this timestep)
        e_max_global = 0.0
        for name in available_models:
            df_tmp = pd.DataFrame({"X": base_df["X"], "Y": base_df["Y"]})
            df_tmp[f"{variable_label}_p"] = preds[name][:, var_idx]
            Z_p = _pivot(df_tmp, f"{variable_label}_p")
            e_max_global = max(
                e_max_global,
                np.nanpercentile(np.abs(Z_true - Z_p), 97)
            )

        # Create subplot row for this timestep
        row_gs = gridspec.GridSpecFromSubplotSpec(
            1,
            N_COLS,
            subplot_spec=master_gs[ts_idx, 0],
            wspace=0.30,
        )

        # ── CFD column ────────────────────────────────────────────────────────
        ax_cfd = fig.add_subplot(row_gs[0, 0])
        cf_cfd = _draw_contourf(
            fig, ax_cfd, X, Y, Z_true, field_cmap, vmin, vmax, levels_cf
        )
        
        title_str = f"CFD\n{disp_str}"
        ax_cfd.set_title(
            title_str,
            fontsize=FS_TITLE - 4,
            fontweight="bold",
            color=field_col,
            pad=3,
            **_serif_kw(),
        )
        _cbar(fig, cf_cfd, ax_cfd, label=field_disp, n_ticks=4)

        # ── Model columns ──────────────────────────────────────────────────────
        for mi, name in enumerate(available_models):
            col_idx = mi + 1
            model_col = MODEL_PALETTE.get(name, "#555")

            df_m = pd.DataFrame({"X": base_df["X"], "Y": base_df["Y"]})
            df_m[f"{variable_label}_p"] = preds[name][:, var_idx]
            Z_pred = _pivot(df_m, f"{variable_label}_p")
            Z_err = np.abs(Z_true - Z_pred)

            r2_val = stats[name][variable_label]["R2"]
            rmse_v = stats[name][variable_label]["RMSE"]

            # Prediction panel
            ax_pred = fig.add_subplot(row_gs[0, col_idx])
            cf_pred = _draw_contourf(
                fig, ax_pred, X, Y, Z_pred, field_cmap, vmin, vmax, levels_cf
            )
            
            title_str = f"{name}\n{disp_str}"
            ax_pred.set_title(
                title_str,
                fontsize=FS_TITLE - 4,
                fontweight="bold",
                color=model_col,
                pad=3,
                **_serif_kw(),
            )
            _cbar(fig, cf_pred, ax_pred, label=field_disp, n_ticks=4)
            _metric_badge(
                ax_pred,
                r"$R^{2}$" + f" = {r2_val:.4f}",
                color=model_col,
            )

    # ── Add main title ─────────────────────────────────────────────────────────
    fig.suptitle(
        f"{variable_label}  ({field_disp})  —  All Timesteps",
        fontsize=FS_HDR,
        fontweight="bold",
        color=field_col,
        y=0.97,
        **_serif_kw(),
    )

    # ── Save ───────────────────────────────────────────────────────────────────
    out_path = os.path.join(
        save_dir,
        f"Dashboard_Variable_{variable_label}_AllTimesteps.png"
    )
    plt.savefig(
        out_path,
        dpi=dpi,
        bbox_inches="tight",
        facecolor=LIGHT_BG,
        edgecolor="none",
    )
    plt.show()

    print(f"\n{'='*80}")
    print(f"  Dashboard saved  ->  '{out_path}'")
    print(f"  Figure size : {fig_w:.1f}\" x {fig_h:.1f}\"  @  {dpi} DPI")
    print(f"  Variable    : {variable_label} ({field_disp})")
    print(f"  Timesteps   : {time_indexes}")
    print(f"  Models      : {', '.join(available_models)}")
    print(f"{'='*80}\n")
    return


# =============================================================================
#  MAIN EXECUTION: GENERATE ALL 4 VARIABLE DASHBOARDS
# =============================================================================

xyt_raw, out_raw = load_data("Mixed_Data")

print(f"\nData loaded  :  xyt_raw {xyt_raw.shape}  |  out_raw {out_raw.shape}")
print(f"Time indexes :  {np.unique(xyt_raw[:, 2]).tolist()}")

TIME_INDEXES = [1, 2, 3, 4]
TIME_MAPPING = {
    1: 0.026,
    2: 0.034,
    3: 0.045,
    4: 0.080,
}

models_dict = trained_models
scalers_dict = trained_scalers

print(f"\nModels dict keys  : {list(models_dict.keys())}")
print(f"Scalers dict keys : {list(scalers_dict.keys())}")

# Generate separate dashboard for EACH variable at ALL timesteps
for variable in LABELS:  # ["U", "V", "P", "PHI"]
    build_single_variable_all_timesteps_dashboard(
        models_dict=models_dict,
        scalers_dict=scalers_dict,
        xyt_raw=xyt_raw,
        out_raw=out_raw,
        variable_label=variable,
        time_indexes=TIME_INDEXES,
        time_mapping=TIME_MAPPING,
        levels_cf=120,
        save_dir="dashboard_output",
        dpi=220,
    )

print("\n" + "="*80)
print("  ALL VARIABLE DASHBOARDS COMPLETED")
print("="*80)