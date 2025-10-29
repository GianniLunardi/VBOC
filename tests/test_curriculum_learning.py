import time 
import pickle
import numpy as np
import torch 
import matplotlib.pyplot as plt
from vboc.utils import parse_args, apply_rc_params, Parameters
from vboc.learning import NeuralNetwork


def validation(x_val, y_val):
    """ Compute the loss wrt to validation data. """
    x_b = torch.split(x_val, params.batch_size)
    y_b = torch.split(y_val, params.batch_size)
    nn_model.eval()
    tot_loss = 0
    y_out = []
    with torch.no_grad():
        for x, y in zip(x_b, y_b):
            y_pred = nn_model(x)
            y_out.append(y_pred)
            loss = loss_fn(y_pred, y)
            tot_loss += loss.item()
        y_out = torch.cat(y_out, dim=0)
    return tot_loss / len(x_batches)


args = parse_args()
apply_rc_params()
params = Parameters(args['system'])
act = args['activation']
nq = args['dofs']
epochs = args['epochs']
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

nn_filename = f'{params.NN_DIR}{nq}dof_{act}_dt{int(params.dt * 1e3)}ms_curriculum.pt'
x_data = np.load(f'{params.DATA_DIR}{nq}dof_vboc_dt{int(params.dt * 1e3)}ms.npy')

n = len(x_data)
mean = np.mean(x_data[:, :nq])
std = np.std(x_data[:, :nq])
x_data[:, :nq] = (x_data[:, :nq] - mean) / std
y_data = np.linalg.norm(x_data[:, nq:], axis=1) #.reshape(n, 1)

# Sort the data
desc_idx = np.argsort(y_data)[::-1]
x_sort = x_data[desc_idx]
y_sort = y_data[desc_idx]

# Velocity direction
for k in range(n):
    if y_sort[k] != 0.:
        x_sort[k, nq:] /= y_sort[k]

train_perc = 0.8
train_size = int(train_perc * n)
val_size = n - train_size

x_sort = torch.Tensor(x_sort).to(device)
y_sort = torch.Tensor(y_sort.reshape(n, 1)).to(device)

x_train, x_val = x_sort[:train_size], x_sort[train_size:]
y_train, y_val = y_sort[:train_size], y_sort[train_size:]

nn_model = NeuralNetwork(nq * 2, params.hidden_size, params.hidden_layers, torch.nn.GELU(approximate='tanh'), 1).to(device)
loss_fn = torch.nn.MSELoss()
optimizer = torch.optim.Adam(nn_model.parameters(), 
                             lr=params.learning_rate,
                             weight_decay=params.weight_decay,
                             amsgrad=True)
   
stages = 10
loss_lp = 1
train_evol, val_evol = [], []

start_time = time.time()

for stage in range(stages): 
    subset_size = int((stage + 1) / stages * train_size)
    print(f'Stage {stage + 1}/{stages} - Training on {subset_size} samples')

    for _ in range(epochs // stages):
        nn_model.train()
        
        idx = torch.randperm(subset_size)
        x_perm, y_perm = x_train[idx], y_train[idx]

        x_batches = torch.split(x_perm, params.batch_size)
        y_batches = torch.split(y_perm, params.batch_size)

        for x, y in zip(x_batches, y_batches):
            y_pred = nn_model(x)
            loss = loss_fn(y_pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_lp = params.beta * loss_lp + (1 - params.beta) * loss.item()

        train_evol.append(loss_lp)

        # Validation
        loss_val = validation(x_val, y_val)
        val_evol.append(loss_val)

        # if e % int(epochs / 10) == 0:
        #     print(f'Epoch [{e}/{epochs}], Train Loss: {loss_lp:.5f}, Val Loss: {loss_val:.5f}')

    # Print some stats after one stage
    print(f'Stage {stage + 1}/{stages} - Train Loss: {loss_lp:.5f}, Val Loss: {loss_val:.5f}')


print('Training completed\n')
elapsed_time = time.time() - start_time
hours = int(elapsed_time // 3600)
minutes = int((elapsed_time % 3600) // 60)
seconds = int(elapsed_time % 60)
print(f'Elapsed training time: {hours}:{minutes:2d}:{seconds:2d}')

# Plot the loss evolution
plt.figure()
plt.grid(True, which='both')
plt.semilogy(train_evol, label='Training', c='b', lw=2)
plt.semilogy(val_evol, label='Validation', c='g', lw=2)
plt.legend()
plt.xlabel('Epochs')
plt.ylabel('MSE Loss (LP filtered)')
plt.title(f'Training evolution, horizon {params.N}')

plt.show()

# num_bins = 10
# plt.figure()
# plt.hist(y_data, bins=num_bins, edgecolor='black', alpha=0.7)
# plt.xlabel('Velocity norm')
# plt.ylabel('Frequency')
# np.argsort

# plt.figure()
# plt.plot(y_data[desc_idx].reshape(-1))
# plt.plot(np.linalg.norm(x_sort[:, nq:], axis=1), c='r', ls='--')
# plt.xlabel('Index')
# plt.ylabel('Velocity norm')


# plt.show()