import time
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
from vboc.abstract import AdamModel
from vboc.utils import parse_args, Parameters, nls, obstacles, apply_rc_params, capsules, capsule_pairs
from vboc.controller import ViabilityController
from vboc.learning import NeuralNetwork, RegressionNN


UNIFORM = 0


def output_uniform_sampling(x_data, y_data, num_bins):
    counts, bin_edges = np.histogram(y_data, bins=num_bins, density=False)
    bin_indices = np.digitize(y_data, bin_edges, right=True) - 1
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
N = params.N
act = args['activation']
nq = args['dofs']
model = AdamModel(params, nq)
# obs_string = '_obs' if params.obs_flag else ''

act_fun = nls[act]
nn_filename = f'{params.NN_DIR}{nq}dof_{act}_dt{int(params.dt * 1e3)}ms.pt'
if act in ['tanh', 'sine']:
    ub = max(model.x_max[nq:]) * np.sqrt(nq)
else:
    ub = 1

x_data = np.load(f'{params.DATA_DIR}{nq}dof_vboc_dt{int(params.dt * 1e3)}ms.npy')
np.random.shuffle(x_data)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
nn_model = NeuralNetwork(model.nx, params.hidden_size, params.hidden_layers, act_fun, ub).to(device)

if args['plot']:
    # Plot the Backward Reachable Set
    from matplotlib import patches
    grid = 2e-2
    controller = ViabilityController(model, obstacles, capsules, capsule_pairs)
    nn_data = torch.load(nn_filename)
    nn_model.load_state_dict(nn_data['model'])
    mean, std = nn_data['mean'], nn_data['std']
    x_fixed = pickle.load(open(f'{params.DATA_DIR}{nq}dof_sec_dt{int(params.dt * 1e3)}ms.pkl', 'rb'))

    for i in range(nq):
        print(f'Plotting {i + 1}th joint')
        plt.figure()

        q, v = np.meshgrid(np.arange(model.x_min[i], model.x_max[i] + grid, grid),
                           np.arange(model.x_min[i + nq], model.x_max[i + nq] + grid, grid))
        q_rav, v_rav = q.ravel(), v.ravel()
        n = len(q_rav)

        x_static = (model.x_max + model.x_min) / 2
        x = np.repeat(x_static.reshape(1, len(x_static)), n, axis=0)
        x[:, i] = q_rav
        x[:, nq + i] = v_rav

        # Compute velocity norm
        y = np.linalg.norm(x[:, nq:], axis=1)

        x_in = np.copy(x)
        # Normalize the joint positions
        x_in[:, :nq] = (x[:, :nq] - mean) / std
        # Velocity direction
        x_in[:, nq:] /= y.reshape(len(y), 1)

        # Predict
        with torch.no_grad():
            y_pred = nn_model(torch.from_numpy(x_in.astype(np.float32)).to(device)).cpu().numpy()
        out = np.array([0 if y[j] > y_pred[j] else 1 for j in range(n)])
        z = out.reshape(q.shape)
        plt.contourf(q, v, z, cmap='coolwarm', alpha=0.8)

        # Plot of the viable samples
        plt.scatter(x_fixed[i][:, i], x_fixed[i][:, nq + i], color='darkgreen', s=20)

        # Remove the joint positions s.t. robot collides with obstacles 
        if params.obs_flag:
            pts = []
            for j in range(len(x)):
                if not controller.checkCollision(x[j]):
                    pts.append(x[j, i])
                else:
                    if len(pts) > 1:
                        origin = (np.min(pts), model.x_min[i + nq])
                        width = np.max(pts) - np.min(pts)
                        height = model.x_max[i + nq] - model.x_min[i + nq]
                        rect = patches.Rectangle(origin, width, height, linewidth=1, edgecolor='black', facecolor='black')
                        plt.gca().add_patch(rect)
                    pts = []  

        plt.xlim([model.x_min[i], model.x_max[i]])
        plt.ylim([model.x_min[i + nq], model.x_max[i + nq]])
        plt.xlabel(rf"$q_{i+1}$")
        plt.ylabel(rf"$\dot q_{i+1}$")
        plt.savefig(f'{params.DATA_DIR}{i + 1}dof_{controller.N}_BRS', bbox_inches='tight')
else:

    loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(nn_model.parameters(), 
                                lr=params.learning_rate,
                                weight_decay=params.weight_decay,
                                amsgrad=True)
    regressor = RegressionNN(params, nn_model, loss_fn, optimizer)

    # Compute inputs and outputs
    n = len(x_data)
    mean = np.mean(x_data[:, :nq])
    std = np.std(x_data[:, :nq])
    x_data[:, :nq] = (x_data[:, :nq] - mean) / std
    y_data = np.linalg.norm(x_data[:, nq:], axis=1).reshape(n, 1)
    for k in range(n):
        if y_data[k] != 0.:
            x_data[k, nq:] /= y_data[k]

    if UNIFORM:
        num_bins = 10
        x_data, y_data = output_uniform_sampling(x_data, y_data.reshape(-1), num_bins)
        y_data = y_data.reshape(n, 1)

    train_size = int(params.train_ratio * n)
    val_size = int(params.val_ratio * n)
    test_size = n - train_size - val_size

    x_data = torch.Tensor(x_data).to(device)
    y_data = torch.Tensor(y_data).to(device)
    x_train_val, y_train_val = x_data[:-test_size], y_data[:-test_size]
    print('Start training\n')
    start_time = time.time()
    train_evol, val_evol = regressor.training(x_train_val, y_train_val, 
                                            train_size, args['epochs'])

    print('Training completed\n')
    elapsed_time = time.time() - start_time
    hours = int(elapsed_time // 3600)
    minutes = int((elapsed_time % 3600) // 60)
    seconds = int(elapsed_time % 60)
    print(f'Elapsed training time: {hours}:{minutes:2d}:{seconds:2d}')

    print('Evaluate the model')
    rmse_train, _ = regressor.testing(x_train_val[:train_size], y_train_val[:train_size])
    print(f'RMSE on Training data: {rmse_train:.5f}')
    rmse_val, _ = regressor.testing(x_train_val[train_size:], y_train_val[train_size:])
    print(f'RMSE on Validation data: {rmse_val:.5f}')

    x_test, y_test = x_data[-test_size:], y_data[-test_size:]
    rmse_test, rel_err = regressor.testing(x_test, y_test)
    print(f'RMSE on Test data: {rmse_test:.5f}')
    print(f'99 % of the data has an error lower than: {torch.quantile(rel_err, 0.99).item():.5f}')
    print(f'99.9 % of the data has an error lower than: {torch.quantile(rel_err, 0.999).item():.5f}')
    print(f'Maximum error wrt test data: {torch.max(rel_err).item():.5f}')

    # Save the model
    torch.save({'mean': mean, 'std': std, 'model': nn_model.state_dict()}, nn_filename)

    # Plot the loss evolution
    plt.figure()
    plt.grid(True, which='both')
    plt.semilogy(train_evol, label='Training', c='b', lw=2)
    plt.semilogy(val_evol, label='Validation', c='g', lw=2)
    plt.legend()
    plt.xlabel('Epochs')
    plt.ylabel('MSE Loss (LP filtered)')
    plt.title(f'Training evolution, horizon {N}')
    plt.savefig(params.DATA_DIR + f'evolution_{N}', bbox_inches='tight')