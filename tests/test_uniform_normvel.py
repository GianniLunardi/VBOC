import time 
import pickle
import numpy as np
import torch 
import matplotlib.pyplot as plt
from vboc.utils import parse_args, apply_rc_params, Parameters


def output_uniform_sampling(x_data, y_data, num_bins):
    counts, bin_edges = np.histogram(y_data, bins=num_bins, density=False)
    bin_indices = np.digitize(y_data, bin_edges, right=True) - 1
    # bin_indices = np.clip(bin_indices, 0, num_bins - 1)
    weights = np.zeros_like(y_data)
    for i in range(num_bins):
        mask = bin_indices == i
        if counts[i] > 0:
            weights[mask] = 1.0 / counts[i]
    weights /= weights.sum() 
    res_idx = np.random.choice(len(y_data), size=len(y_data), replace=True, p=weights)

    return x_data[res_idx], y_data[res_idx]


args = parse_args()
apply_rc_params()
params = Parameters(args['system'])
act = args['activation']
nq = args['dofs']
epochs = args['epochs']

nn_filename = f'{params.NN_DIR}{nq}dof_{act}_dt{int(params.dt * 1e3)}ms_curriculum.pt'
x_data = np.load(f'{params.DATA_DIR}{nq}dof_vboc_dt{int(params.dt * 1e3)}ms.npy')

n = len(x_data)
mean = np.mean(x_data[:, :nq])
std = np.std(x_data[:, :nq])
x_data[:, :nq] = (x_data[:, :nq] - mean) / std
y_data = np.linalg.norm(x_data[:, nq:], axis=1) #.reshape(n, 1)

# Resample data
num_bins = 10
x_res, y_res = output_uniform_sampling(x_data, y_data, num_bins)


plt.figure()
plt.hist(y_data, bins=num_bins, edgecolor='black', alpha=0.8, color='blue', label='Original')
plt.hist(y_res, bins=num_bins, edgecolor='black', alpha=0.6, color='red', label='Resampled')
plt.xlabel('Velocity norm')
plt.ylabel('Frequency')

plt.show()