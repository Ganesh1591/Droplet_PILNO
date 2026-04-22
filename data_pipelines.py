import os
import glob
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.interpolate import griddata

def load_data(folder_path):
    files = sorted(glob.glob(os.path.join(folder_path, "Droplet_data_*.dat")))
    X_list, Y_list, T_list, U, V, P, PHI = [], [], [], [], [], [], []
    
    for f in files:
        t = int(f.split("_")[-1].split(".")[0])
        df = pd.read_csv(f, sep='\\s+', skiprows=0, header=None,
                         names=["X", "Y", "U", "V", "P", "PHI"])
        n = len(df)
        X_list.append(df["X"].values.reshape(-1, 1))
        Y_list.append(df["Y"].values.reshape(-1, 1))
        T_list.append(np.full((n, 1), t))
        PHI.append(df["PHI"].values.reshape(-1, 1))
        U.append(df["U"].values.reshape(-1, 1))
        V.append(df["V"].values.reshape(-1, 1))
        P.append(df["P"].values.reshape(-1, 1))

    xyt = np.hstack([np.vstack(X_list), np.vstack(Y_list), np.vstack(T_list)])
    out = np.hstack([np.vstack(U), np.vstack(V), np.vstack(P), np.vstack(PHI)])
    return xyt, out

def normalize(data):
    scaler = MinMaxScaler(feature_range=(-1, 1))
    return scaler.fit_transform(data), scaler

def reshape_to_grid(xyt, out, grid_shape=(64, 64), n_times=None):
    """
    Reshape point-wise data to grid: (n_times, height, width, 3) for input (x,y,t),
    (n_times, height, width, 4) for output (u,v,p,phi).
    Interpolate if needed.
    """
    if n_times is None:
        n_times = len(set(xyt[:, 2]))  # Infer from unique t
    points = xyt[:, :2]  # (x,y)
    grid_x, grid_y = np.meshgrid(np.linspace(points[:,0].min(), points[:,0].max(), grid_shape[1]),
                                 np.linspace(points[:,1].min(), points[:,1].max(), grid_shape[0]))
    grid_points = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
    
    xyt_grid = []
    out_grid = []
    for t in sorted(set(xyt[:, 2])):
        mask = xyt[:, 2] == t
        t_points = points[mask]
        t_out = out[mask]
        t_values = griddata(t_points, out[mask], grid_points, method='linear')
        t_values = t_values.reshape(grid_shape[0], grid_shape[1], -1)
        out_grid.append(t_values)
        
        # Simplified: create (h,w,3) with x,y,t
        t_xyt = np.stack([grid_x, grid_y, np.full_like(grid_x, t)], axis=-1)
        xyt_grid.append(t_xyt)
    
    return np.array(xyt_grid), np.array(out_grid)
