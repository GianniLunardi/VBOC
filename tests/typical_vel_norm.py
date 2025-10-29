import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from vboc.learning import NeuralNetwork


x_data = np.load('../data/4dof_vboc_obs.npy')
v_norm = np.linalg.norm(x_data[:, 4:], axis=1)  
max_v = np.pi * 2

model = NeuralNetwork(8, 256, 1, nn.GELU())
nn_data = torch.load('../nn_models/z1/4dof_gelu_obs.pt')
model.load_state_dict(nn_data['model'])
x_in = np.copy(x_data)
x_in[:, :4] = (x_data[:, :4] - nn_data['mean']) / nn_data['std']
x_in[:, 4:] /= v_norm.reshape(len(v_norm), 1)

with torch.no_grad():
    model.eval()
    v_pred = model(torch.Tensor(x_in)).numpy()
    v_pred_2 = model(torch.Tensor(x_in)).numpy() * (100 - 2) / 100
    v_pred_5 = model(torch.Tensor(x_in)).numpy() * (100 - 5) / 100
    v_pred_10 = model(torch.Tensor(x_in)).numpy() * (100 - 10) / 100

bins = np.linspace(0, max_v, 10)

x_traj = np.load('../data/4dof_trajx_obs.npy')
x0_traj = x_traj[:, 0, :]
v0_norm = np.linalg.norm(x0_traj[:, 4:], axis=1)  

plt.figure()
plt.hist(v_norm, bins=bins, color='b', alpha=0.75, label='Real')
plt.hist(v_pred, bins=bins, color='r', alpha=0.6, label='Predicted')
plt.hist(v0_norm, bins=bins, color='g', alpha=0.6, label='10 %')
plt.xlabel('Velocity norm')
plt.ylabel('Frequency')
plt.xticks(bins)
plt.legend()

plt.figure()
plt.hist(v_pred_2, bins=bins, color='g', alpha=0.75, label='Real')

plt.figure()
plt.hist(v_pred_5, bins=bins, color='g', alpha=0.75, label='Real')

plt.figure()
plt.hist(v_pred_10, bins=bins, color='g', alpha=0.75, label='Real')
plt.show()