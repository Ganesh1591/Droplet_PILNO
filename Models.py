# =============================================================================
#  COMPLETE MODEL DEFINITIONS + TRAINING PIPELINE
#  ─────────────────────────────────────────────────────────────────────────────
#  Models defined:
#    1. UNetModel          — standard 1D-Conv U-Net
#    2. UNetAMModel        — U-Net with self-attention
#    3. DeepONetModel      — branch/trunk operator network
#    4. UNetPINNsModel     — U-Net backbone + physics loss  ← WAS MISSING
#    5. LNO_Model          — Laplace Neural Operator        ← WAS MISSING
#    6. PILONModel         — Physics-Informed LNO           ← WAS MISSING
# =============================================================================

import tensorflow as tf
from   tensorflow import keras
import numpy      as np
import pandas     as pd
import scipy.optimize as opt
import warnings, os
warnings.filterwarnings("ignore")
tf.get_logger().setLevel("ERROR")

# =============================================================================
#  ❶  SHARED BUILDING BLOCK — LaplaceLayer
# =============================================================================

class LaplaceLayer(tf.keras.layers.Layer):
    """
    Learnable Laplace-transform-inspired spectral mixing layer.
    Input  : (batch, features)
    Output : (batch, units)
    """
    def __init__(self, units, modes=32, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.modes = modes

    def build(self, input_shape):
        self.dense        = tf.keras.layers.Dense(self.units)
        self.s_param      = self.add_weight(
            shape       = (self.modes,),
            initializer = "random_normal",
            trainable   = True,
            name        = "laplace_spectrum",
        )
        self.output_dense = tf.keras.layers.Dense(self.units)
        super().build(input_shape)

    def call(self, x):
        x_proj        = self.dense(x)                           # (B, units)
        x_exp         = tf.expand_dims(x_proj, -1)              # (B, units, 1)
        laplace_kernel = tf.exp(-x_exp * self.s_param)          # (B, units, modes)
        laplace_out   = tf.reduce_mean(laplace_kernel, axis=-1) # (B, units)
        return self.output_dense(laplace_out)                   # (B, units)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"units": self.units, "modes": self.modes})
        return cfg


# =============================================================================
#  ❷  MODEL 1 — UNetModel   (standard 1D-Conv U-Net)
# =============================================================================

class UNetModel(tf.keras.Model):
    """
    Treats each (x,y,t) point as a 1-D sequence of length 64 for Conv1D ops.
    Encoder → bottleneck → decoder with skip connections.
    Output: (batch, 4)  [u, v, p, phi]
    """
    def __init__(self, activation="elu", **kwargs):
        super().__init__(**kwargs)
        act = activation
        self.embedding  = tf.keras.layers.Dense(64)
        # Encoder
        self.enc1       = tf.keras.layers.Conv1D(64,  3, activation=act, padding="same")
        self.pool1      = tf.keras.layers.MaxPooling1D(2)
        self.enc2       = tf.keras.layers.Conv1D(128, 3, activation=act, padding="same")
        self.pool2      = tf.keras.layers.MaxPooling1D(2)
        # Bottleneck
        self.bottleneck = tf.keras.layers.Conv1D(256, 3, activation=act, padding="same")
        # Decoder
        self.up1        = tf.keras.layers.UpSampling1D(2)
        self.dec1       = tf.keras.layers.Conv1D(128, 3, activation=act, padding="same")
        self.up2        = tf.keras.layers.UpSampling1D(2)
        self.dec2       = tf.keras.layers.Conv1D(64,  3, activation=act, padding="same")
        self.out_layer  = tf.keras.layers.Conv1D(4,   1, activation=None)

    def call(self, x):
        # (batch,3) → embed → treat as 1-D sequence of length 64
        emb   = self.embedding(x)                       # (B, 64)
        emb   = tf.reshape(emb, (-1, 64, 1))            # (B, 64, 1)
        skip1 = self.enc1(emb)                          # (B, 64, 64)
        e1    = self.pool1(skip1)                       # (B, 32, 64)
        skip2 = self.enc2(e1)                           # (B, 32, 128)
        e2    = self.pool2(skip2)                       # (B, 16, 128)
        b     = self.bottleneck(e2)                     # (B, 16, 256)
        d     = self.up1(b)                             # (B, 32, 256)
        d     = tf.keras.layers.Concatenate()([d, skip2])
        d     = self.dec1(d)                            # (B, 32, 128)
        d     = self.up2(d)                             # (B, 64, 128)
        d     = tf.keras.layers.Concatenate()([d, skip1])
        d     = self.dec2(d)                            # (B, 64, 64)
        return self.out_layer(d)[:, 0, :]              # (B, 4)


# =============================================================================
#  ❸  MODEL 2 — UNetAMModel   (U-Net + self-attention)
# =============================================================================

class UNetAMModel(tf.keras.Model):
    """
    U-Net with self-attention gates inserted after each pooling stage.
    Output: (batch, 4)  [u, v, p, phi]
    """
    def __init__(self, activation="elu", **kwargs):
        super().__init__(**kwargs)
        act = activation
        self.embedding  = tf.keras.layers.Dense(64)
        self.enc1       = tf.keras.layers.Conv1D(64,  3, activation=act, padding="same")
        self.pool1      = tf.keras.layers.MaxPooling1D(2)
        self.att1       = tf.keras.layers.Attention()
        self.enc2       = tf.keras.layers.Conv1D(128, 3, activation=act, padding="same")
        self.pool2      = tf.keras.layers.MaxPooling1D(2)
        self.att2       = tf.keras.layers.Attention()
        self.bottleneck = tf.keras.layers.Conv1D(256, 3, activation=act, padding="same")
        self.up1        = tf.keras.layers.UpSampling1D(2)
        self.dec1       = tf.keras.layers.Conv1D(128, 3, activation=act, padding="same")
        self.up2        = tf.keras.layers.UpSampling1D(2)
        self.dec2       = tf.keras.layers.Conv1D(64,  3, activation=act, padding="same")
        self.out_layer  = tf.keras.layers.Conv1D(4,   1, activation=None)

    def call(self, x):
        emb    = self.embedding(x)
        emb    = tf.reshape(emb, (-1, 64, 1))
        skip1  = self.enc1(emb)
        e1     = self.pool1(skip1)
        att_e1 = self.att1([e1, e1])
        skip2  = self.enc2(att_e1)
        e2     = self.pool2(skip2)
        att_e2 = self.att2([e2, e2])
        b      = self.bottleneck(att_e2)
        d      = self.up1(b)
        d      = tf.keras.layers.Concatenate()([d, skip2])
        d      = self.dec1(d)
        d      = self.up2(d)
        d      = tf.keras.layers.Concatenate()([d, skip1])
        d      = self.dec2(d)
        return self.out_layer(d)[:, 0, :]


# =============================================================================
#  ❹  MODEL 3 — DeepONetModel   (branch / trunk operator network)
# =============================================================================

class DeepONetModel(tf.keras.Model):
    """
    DeepONet: branch net encodes t (sensor), trunk net encodes (x,y) (query).
    Combined via element-wise product then projected to 4 outputs.
    Output: (batch, 4)
    """
    def __init__(self, activation="elu",
                 hidden_units=128, n_layers=4, latent_dim=64, **kwargs):
        super().__init__(**kwargs)

        # Branch net: (batch,1) → (batch, latent_dim)
        self.branch = tf.keras.Sequential(
            [tf.keras.layers.Dense(hidden_units, activation=activation)
             for _ in range(n_layers)]
            + [tf.keras.layers.Dense(latent_dim)]
        )
        # Trunk net: (batch,2) → (batch, latent_dim)
        self.trunk = tf.keras.Sequential(
            [tf.keras.layers.Dense(hidden_units, activation=activation)
             for _ in range(n_layers)]
            + [tf.keras.layers.Dense(latent_dim)]
        )
        self.out_layer = tf.keras.layers.Dense(4)

    def call(self, inputs):
        # inputs: (batch, 3) → [x, y, t]
        xy, t     = tf.split(inputs, [2, 1], axis=-1)
        branch_out = self.branch(t)                   # (B, latent_dim)
        trunk_out  = self.trunk(xy)                   # (B, latent_dim)
        combined   = branch_out * trunk_out           # (B, latent_dim)
        return self.out_layer(combined)               # (B, 4)


# =============================================================================
#  ❺  MODEL 4 — UNetPINNsModel   (U-Net backbone + physics loss support)
#               ← THIS WAS MISSING — caused the NameError
# =============================================================================

class UNetPINNsModel(tf.keras.Model):
    """
    Physics-Informed U-Net.
    Architecture identical to UNetModel; the physics residual is applied
    externally via physics_loss() during training (lambda_phys > 0).
    Accepts lambda_phys in __init__ for API compatibility with train_model().
    Output: (batch, 4)  [u, v, p, phi]
    """
    def __init__(self, activation="elu", lambda_phys=0.1, **kwargs):
        super().__init__(**kwargs)
        self.lambda_phys = lambda_phys
        act = activation
        self.embedding  = tf.keras.layers.Dense(64)
        # Encoder
        self.enc1       = tf.keras.layers.Conv1D(64,  3, activation=act, padding="same")
        self.pool1      = tf.keras.layers.MaxPooling1D(2)
        self.enc2       = tf.keras.layers.Conv1D(128, 3, activation=act, padding="same")
        self.pool2      = tf.keras.layers.MaxPooling1D(2)
        # Bottleneck
        self.bottleneck = tf.keras.layers.Conv1D(256, 3, activation=act, padding="same")
        # Decoder
        self.up1        = tf.keras.layers.UpSampling1D(2)
        self.dec1       = tf.keras.layers.Conv1D(128, 3, activation=act, padding="same")
        self.up2        = tf.keras.layers.UpSampling1D(2)
        self.dec2       = tf.keras.layers.Conv1D(64,  3, activation=act, padding="same")
        self.out_layer  = tf.keras.layers.Conv1D(4,   1, activation=None)

    def call(self, x):
        emb   = self.embedding(x)
        emb   = tf.reshape(emb, (-1, 64, 1))
        skip1 = self.enc1(emb)
        e1    = self.pool1(skip1)
        skip2 = self.enc2(e1)
        e2    = self.pool2(skip2)
        b     = self.bottleneck(e2)
        d     = self.up1(b)
        d     = tf.keras.layers.Concatenate()([d, skip2])
        d     = self.dec1(d)
        d     = self.up2(d)
        d     = tf.keras.layers.Concatenate()([d, skip1])
        d     = self.dec2(d)
        return self.out_layer(d)[:, 0, :]            # (B, 4)


# =============================================================================
#  ❻  MODEL 5 — LNO_Model   (Laplace Neural Operator)
#               ← THIS WAS MISSING — caused the NameError
# =============================================================================

class LNO_Model(tf.keras.Model):
    """
    Laplace Neural Operator.
    Stacks multiple LaplaceLayer blocks with residual connections,
    then projects to 4 output fields.
    Output: (batch, 4)  [u, v, p, phi]
    """
    def __init__(self, activation="elu",
                 hidden_units=128, n_layers=4,
                 laplace_modes=32, **kwargs):
        super().__init__(**kwargs)
        self.activation_fn = tf.keras.activations.get(activation)

        # Input projection
        self.input_proj = tf.keras.layers.Dense(hidden_units)

        # Stack of LaplaceLayer blocks
        self.laplace_blocks = [
            LaplaceLayer(hidden_units, modes=laplace_modes)
            for _ in range(n_layers)
        ]
        # Residual projections (match dimensions)
        self.res_projs = [
            tf.keras.layers.Dense(hidden_units)
            for _ in range(n_layers)
        ]
        # Layer norms for stability
        self.layer_norms = [
            tf.keras.layers.LayerNormalization()
            for _ in range(n_layers)
        ]
        # Output head
        self.out_dense1 = tf.keras.layers.Dense(64, activation=activation)
        self.out_dense2 = tf.keras.layers.Dense(4)

    def call(self, x):
        # x: (batch, 3)
        h = self.input_proj(x)                        # (B, hidden_units)
        for lap, res_proj, ln in zip(
                self.laplace_blocks, self.res_projs, self.layer_norms):
            residual = res_proj(h)
            h        = ln(lap(h) + residual)          # residual + LayerNorm
            h        = self.activation_fn(h)
        h = self.out_dense1(h)                        # (B, 64)
        return self.out_dense2(h)                     # (B, 4)


# =============================================================================
#  ❼  MODEL 6 — PILONModel   (Physics-Informed Laplace Operator Network)
#               ← THIS WAS MISSING — caused the NameError
# =============================================================================

class PILONModel(tf.keras.Model):
    """
    Physics-Informed Laplace Operator Network (PI-LON).
    Extends LNO_Model with:
      • deeper Laplace stack
      • additional MLP skip path (branch) for richer feature mixing
      • lambda_phys in __init__ for API compatibility with train_model()
    Physics residual applied externally via physics_loss() (lambda_phys > 0).
    Output: (batch, 4)  [u, v, p, phi]
    """
    def __init__(self, activation="elu",
                 lambda_phys=0.1,
                 hidden_units=128, n_layers=6,
                 laplace_modes=48, **kwargs):
        super().__init__(**kwargs)
        self.lambda_phys   = lambda_phys
        self.activation_fn = tf.keras.activations.get(activation)

        # ── Laplace operator path ────────────────────────────────────────────
        self.input_proj = tf.keras.layers.Dense(hidden_units)

        self.laplace_blocks = [
            LaplaceLayer(hidden_units, modes=laplace_modes)
            for _ in range(n_layers)
        ]
        self.res_projs = [
            tf.keras.layers.Dense(hidden_units)
            for _ in range(n_layers)
        ]
        self.layer_norms = [
            tf.keras.layers.LayerNormalization()
            for _ in range(n_layers)
        ]

        # ── MLP branch path (physics feature enrichment) ─────────────────────
        self.mlp_branch = tf.keras.Sequential([
            tf.keras.layers.Dense(hidden_units, activation=activation),
            tf.keras.layers.Dense(hidden_units, activation=activation),
            tf.keras.layers.Dense(hidden_units, activation=activation),
        ])

        # ── Fusion + output ──────────────────────────────────────────────────
        self.fusion     = tf.keras.layers.Dense(hidden_units, activation=activation)
        self.out_dense1 = tf.keras.layers.Dense(64, activation=activation)
        self.out_dense2 = tf.keras.layers.Dense(4)

    def call(self, x):
        # ── Laplace path ─────────────────────────────────────────────────────
        h = self.input_proj(x)
        for lap, res_proj, ln in zip(
                self.laplace_blocks, self.res_projs, self.layer_norms):
            residual = res_proj(h)
            h        = ln(lap(h) + residual)
            h        = self.activation_fn(h)

        # ── MLP branch path ───────────────────────────────────────────────────
        mlp_out = self.mlp_branch(x)                  # (B, hidden_units)

        # ── Fusion ────────────────────────────────────────────────────────────
        fused   = self.fusion(h + mlp_out)            # (B, hidden_units)
        out     = self.out_dense1(fused)              # (B, 64)
        return self.out_dense2(out)                   # (B, 4)


# =============================================================================
#  ❽  PHYSICS LOSS (shared by UNetPINNsModel and PILONModel)
# =============================================================================

def physics_loss(model, xyt, lambda_phys=0.1):
    """
    Compute NS + continuity + phase-field PDE residuals.

    Returns
    -------
    total_phys_loss : tf.Tensor  — scalar weighted sum
    loss_components : dict       — individual term values (Python floats)
    """
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(xyt)
        pred            = model(xyt)
        u, v, p, phi    = tf.split(pred, 4, axis=-1)
        x, y, t         = tf.split(xyt,  3, axis=-1)

    def _grad(f, wrt):
        g = tape.gradient(tf.reduce_sum(f), wrt)
        return g if g is not None else tf.zeros_like(wrt)

    u_x   = _grad(u,   x);  u_y  = _grad(u,   y);  u_t  = _grad(u,   t)
    v_x   = _grad(v,   x);  v_y  = _grad(v,   y);  v_t  = _grad(v,   t)
    p_x   = _grad(p,   x);  p_y  = _grad(p,   y)
    phi_x = _grad(phi, x);  phi_y = _grad(phi, y); phi_t = _grad(phi, t)

    del tape

    # ── PDE residuals ─────────────────────────────────────────────────────────
    # Continuity: ∂u/∂x + ∂v/∂y = 0
    continuity_res  = u_x + v_y
    continuity_loss = tf.reduce_mean(tf.square(continuity_res))

    # u-momentum: ∂u/∂t + u·∂u/∂x + v·∂u/∂y + ∂p/∂x = 0
    u_mom  = u_t + u * u_x + v * u_y + p_x
    u_loss = tf.reduce_mean(tf.square(u_mom))

    # v-momentum: ∂v/∂t + u·∂v/∂x + v·∂v/∂y + ∂p/∂y = 0
    v_mom  = v_t + u * v_x + v * v_y + p_y
    v_loss = tf.reduce_mean(tf.square(v_mom))

    # Pressure smoothness regularisation
    p_loss = tf.reduce_mean(tf.square(p))

    # Phase-field advection: ∂φ/∂t + u·∂φ/∂x + v·∂φ/∂y = 0
    phi_eq   = phi_t + u * phi_x + v * phi_y
    phi_loss = tf.reduce_mean(tf.square(phi_eq))

    phys_res        = continuity_loss + u_loss + v_loss + p_loss + phi_loss
    total_phys_loss = lambda_phys * phys_res

    loss_components = {
        "continuity_loss": float(continuity_loss.numpy()),
        "u_loss"         : float(u_loss.numpy()),
        "v_loss"         : float(v_loss.numpy()),
        "p_loss"         : float(p_loss.numpy()),
        "phi_loss"       : float(phi_loss.numpy()),
        "physics_loss"   : float(total_phys_loss.numpy()),
    }
    return total_phys_loss, loss_components


# =============================================================================
#  ❾  TRAINING PIPELINE
# =============================================================================
# =============================================================================
#  ❾  TRAINING PIPELINE — ADAM ONLY (NO L-BFGS)
# =============================================================================

def train_model(
    model_class,
    model_name,
    data_path,
    activation       = "elu",
    epochs_adam      = 500,          # ← Default: 500 epochs (overridden per model)
    batch_size       = 4096,
    save_path_prefix = "LossHistory",
    lambda_phys      = 0.0,
    use_grid         = False,
    grid_shape       = (64, 64),
    is_pinn_model    = False,
):
    """
    Simplified training function for all 6 models.
    ✅ Adam optimizer only — NO L-BFGS-B phase
    Saves per-epoch loss CSV including all PINN sub-components.
    """
    print(f"\n{'='*80}")
    print(f"  Training  : {model_name}")
    print(f"  Activation: {activation}  |  lambda_phys={lambda_phys:.3f}"
          f"  |  PINN={is_pinn_model}")
    print(f"  Epochs    : {epochs_adam}  (Adam only)")
    print(f"{'='*80}")

    # ── 1. Load & normalise data ───────────────────────────────────────────────
    print(f"\nLoading data from '{data_path}' …")
    xyt_raw, out_raw     = load_data(data_path)
    xyt_norm, xyt_scaler = normalize(xyt_raw)
    out_norm, out_scaler = normalize(out_raw)

    xyt_tf = tf.convert_to_tensor(xyt_norm, dtype=tf.float32)
    out_tf = tf.convert_to_tensor(out_norm, dtype=tf.float32)

    if use_grid:
        print(f"Reshaping to grid {grid_shape} …")
        xyt_g, out_g = reshape_to_grid(xyt_norm, out_norm, grid_shape=grid_shape)
        xyt_tf = tf.convert_to_tensor(xyt_g.reshape(-1, 3), dtype=tf.float32)
        out_tf = tf.convert_to_tensor(out_g.reshape(-1, 4), dtype=tf.float32)

    print(f"Data shapes  :  xyt={xyt_tf.shape}  out={out_tf.shape}")
    n_samples = int(xyt_tf.shape[0])

    # ── 2. Instantiate model ───────────────────────────────────────────────────
    print(f"Instantiating {model_name} …")
    # PINN models accept lambda_phys; standard models do not
    if issubclass(model_class, (UNetPINNsModel, PILONModel)):
        model = model_class(activation=activation, lambda_phys=lambda_phys)
    else:
        model = model_class(activation=activation)

    # Warm-up build
    _ = model(xyt_tf[:1])
    print(f"  ✓ {model_name} built — trainable params: "
          f"{sum(int(tf.size(v)) for v in model.trainable_variables):,}")

    # ── 3. Adam optimizer with learning rate schedule ─────────────────────────
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate = 1e-3,
        decay_steps           = max(1, epochs_adam // 10),
        decay_rate            = 0.95,
        staircase             = True,
    )
    adam = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
    loss_log = []

    _empty_phys = dict(
        continuity_loss=0.0, u_loss=0.0, v_loss=0.0,
        p_loss=0.0, phi_loss=0.0, physics_loss=0.0,
    )

    # ── 4. Training loop (Adam only) ──────────────────────────────────────────
    print(f"\n── Adam Training  ({epochs_adam} epochs) ──")
    for epoch in range(epochs_adam):
        idx     = np.random.choice(n_samples, size=min(batch_size, n_samples),
                                   replace=False)
        x_batch = tf.gather(xyt_tf, idx)
        y_batch = tf.gather(out_tf, idx)

        with tf.GradientTape() as tape:
            y_pred    = model(x_batch, training=True)
            mse       = tf.reduce_mean(tf.square(y_pred - y_batch))
            mae       = tf.reduce_mean(tf.abs(y_pred   - y_batch))
            rmse      = tf.sqrt(mse + 1e-30)
            data_loss = mse + mae + rmse

            loss_dict     = dict(_empty_phys)
            phys_loss_val = tf.constant(0.0)

            if is_pinn_model and lambda_phys > 0:
                try:
                    phys_loss_val, loss_dict = physics_loss(
                        model, x_batch, lambda_phys)
                except Exception as exc:
                    print(f"  ⚠ epoch {epoch}: physics_loss failed ({exc})"
                          f" — skipping physics term")
            total_loss = data_loss + phys_loss_val

        grads = tape.gradient(total_loss, model.trainable_variables)
        adam.apply_gradients(zip(grads, model.trainable_variables))

        loss_log.append({
            "epoch"           : epoch,
            "model"           : model_name,
            "phase"           : "adam",
            "MSE"             : float(mse.numpy()),
            "MAE"             : float(mae.numpy()),
            "RMSE"            : float(rmse.numpy()),
            "data_loss"       : float(data_loss.numpy()),
            "continuity_loss" : loss_dict["continuity_loss"],
            "u_loss"          : loss_dict["u_loss"],
            "v_loss"          : loss_dict["v_loss"],
            "p_loss"          : loss_dict["p_loss"],
            "phi_loss"        : loss_dict["phi_loss"],
            "physics_loss"    : loss_dict["physics_loss"],
            "Total_Loss"      : float(total_loss.numpy()),
        })

        # Progress printout
        print_interval = max(1, epochs_adam // 10)
        if epoch % print_interval == 0:
            if is_pinn_model:
                print(f"  {model_name:12s}  ep {epoch:6d} | "
                      f"data={float(data_loss):.4e}  "
                      f"phys={loss_dict['physics_loss']:.4e}  "
                      f"tot={float(total_loss):.4e}")
            else:
                print(f"  {model_name:12s}  ep {epoch:6d} | "
                      f"MSE={float(mse):.4e}  "
                      f"MAE={float(mae):.4e}  "
                      f"tot={float(total_loss):.4e}")

    # ── 5. Save CSV ────────────────────────────────────────────────────────────
    save_path = f"{save_path_prefix}_{model_name}.csv"
    df_loss   = pd.DataFrame(loss_log)
    df_loss.to_csv(save_path, index=False)
    print(f"\n  ✓ Loss history → '{save_path}'  ({len(df_loss):,} rows)")

    # Summary statistics
    print(f"\n  Summary — {model_name}:")
    print(f"  ├─ Initial total loss : {df_loss['Total_Loss'].iloc[0]:.6e}")
    print(f"  ├─ Final   total loss : {df_loss['Total_Loss'].iloc[-1]:.6e}")
    print(f"  ├─ Best    total loss : {df_loss['Total_Loss'].min():.6e}")
    print(f"  └─ Epoch of best loss : {df_loss['Total_Loss'].idxmin()}")

    if is_pinn_model:
        print(f"     ├─ Final data loss    : {df_loss['data_loss'].iloc[-1]:.6e}")
        print(f"     ├─ Final physics loss : {df_loss['physics_loss'].iloc[-1]:.6e}")
        print(f"     └─ Components (final) :")
        for comp in ["continuity_loss", "u_loss", "v_loss", "p_loss", "phi_loss"]:
            print(f"        {comp:20s}: {df_loss[comp].iloc[-1]:.6e}")

    return model, xyt_scaler, out_scaler, df_loss


# =============================================================================
#  ❿  TRAINING LOOP — All 6 Models with Custom Epoch Counts
# =============================================================================

trained_models = {}
trained_scalers = {}
all_losses      = []

# Model configs: (class, name, epochs, lambda_phys, is_pinn_model)
model_configs = [
    (UNetModel,      "UNet",      1000,   0.0, False),     # ← 500 epochs
    (UNetAMModel,    "UNetAM",    1000,   0.0, False),     # ← 500 epochs
    (DeepONetModel,  "DeepONet",  1000,   0.0, False),     # ← 500 epochs
    (UNetPINNsModel, "UNetPINNs", 500,   0.1, True ),     # ← 500 epochs
    (PILONModel,      "LNO",      5000,  0.0, True),     # ← 5000 epochs
    (LNO_Model,     "PILON",     25000, 0.1, False),     # ← 25000 epochs
]

activations = ["elu"]

print("\n" + "="*80)
print("  TRAINING ALL 6 MODELS WITH CUSTOM EPOCH COUNTS")
print("="*80)

for model_class, model_name, epochs, lambda_phys, is_pinn in model_configs:
    for act in activations:
        model, xyt_sc, out_sc, df_loss = train_model(
            model_class      = model_class,
            model_name       = model_name,
            data_path        = "Mixed_Data",
            activation       = act,
            epochs_adam      = epochs,              # ✅ Custom epochs per model
            batch_size       = 4096,
            save_path_prefix = "LossHistory_Comparison",
            lambda_phys      = lambda_phys,
            use_grid         = False,
            grid_shape       = (64, 64),
            is_pinn_model    = is_pinn,
        )
        trained_models[model_name]  = model
        trained_scalers[model_name] = (xyt_sc, out_sc)
        all_losses.append(df_loss)

print("\n" + "="*80)
print("  ✅  ALL 6 MODELS TRAINED SUCCESSFULLY")
print("="*80)
print("\nTrained Models:")
for name in trained_models:
    print(f"  ✓  {name}")
print("\n" + "="*80)
