import torch
import numpy as np
import matplotlib.pyplot as plt
from vboc.utils import parse_args, Parameters, obstacles
from vboc.abstract import AdamModel
from vboc.controller import SafeBackupController
from vboc.learning import StateTrajectoryNetwork


WARM_START = 0
SOL_NOISE = 0

args = parse_args()
params = Parameters(args['system'])
params.build = args['build']
nq = args['dofs']
model = AdamModel(params, nq)
sm = args['alpha']
obs_string = '_obs' if params.obs_flag else ''
controller = SafeBackupController(model, obstacles)

traj_x = np.load(f'{params.DATA_DIR}{nq}dof_trx_alpha{int(sm)}{obs_string}.npy')
traj_u = np.load(f'{params.DATA_DIR}{nq}dof_tru_alpha{int(sm)}{obs_string}.npy')
n = len(traj_x)
test_size = 1000

x_traj = traj_x[-test_size:]
u_traj = traj_u[-test_size:]
x_init = x_traj[:, 0, :]

nn_filename = f'{params.NN_DIR}{nq}dof_trx_alpha{int(sm)}{obs_string}.pt'
x_bounds = torch.Tensor(np.vstack([model.x_min, model.x_max]))
traj_nn = StateTrajectoryNetwork(model.nx, params.hidden_size, params.N, x_bounds)
traj_nn.load_state_dict(torch.load(nn_filename))

i = 46
x0 = x_init[i]
x0 = np.array([-0.71946878,  2.94701802, -2.85080749, -1.496771,    0.75399507,  0.02075453,
  0.1005445,   0.04047956  ])
print(f'Initial state: {x0}')
if WARM_START:
    # Warm start with the neural network
    with torch.no_grad():
        x_pred = traj_nn(torch.Tensor(x0)).numpy()
    # Reshape the original trajectory
    x_pred = np.reshape(x_pred, (controller.N, model.nx))
    # Add the initial condition
    x_guess = np.vstack([x0, x_pred])
    u_guess = np.diff(x_guess[:, model.nq:], axis=0) / params.dt
elif SOL_NOISE:
    # Warm start using the previous solution with noise
    x_guess = x_traj[i] + np.random.normal(0, 0.01, x_traj[i].shape)
    u_guess = u_traj[i] + np.random.normal(0, 0.01, u_traj[i].shape)
else:
    x_guess = np.full((controller.N + 1, model.nx), x0)
    u_guess = np.zeros((controller.N, model.nu))

controller.setGuess(x_guess, u_guess)
x_star, u_star = controller.solve(x0)
controller.ocp_solver.print_statistics()
time_solver = controller.ocp_solver.get_stats('time_tot')
iter_solver = controller.ocp_solver.get_stats('sqp_iter')
if x_star is not None:
    print(f'Solution found in {time_solver:.2f} s and {iter_solver} iterations')


t = np.arange(controller.N + 1) * params.dt
fig, ax = plt.subplots(4, 1, sharex=True)
for j in range(model.nq):
    ax[j].grid(True)   
    ax[j].plot(t, x_guess[:, j], ls='--', lw = 2, c='r', label=fr'$q_{j}^g$')
    ax[j].plot(t, x_traj[i, :, j], lw = 2, c='g', label=fr'$q_{j}$')
    ax[j].plot(t, x_star[:, j], lw = 2, c='b', label=fr'$q_{j}^*$')
    ax[j].set_ylabel(fr'$q_{j}$')
    ax[j].legend()
ax[-1].set_xlabel('Time [s]')
plt.tight_layout()
plt.suptitle('Position')

fig, ax = plt.subplots(4, 1, sharex=True)
for j in range(model.nq):
    ax[j].grid(True)
    ax[j].plot(t, x_guess[:, j + model.nq], ls='--', lw = 2, c='r', label=fr'$\dot q_{j}^g$')
    ax[j].plot(t, x_traj[i, :, j + model.nq], lw = 2, c='g', label=fr'$\dot q_{j}$')
    ax[j].plot(t, x_star[:, j + model.nq], lw = 2, c='b', label=fr'$\dot q_{j}^*$')
    ax[j].set_ylabel(fr'$\dot q_{j}$')
    ax[j].legend()
ax[-1].set_xlabel('Time [s]')
plt.tight_layout()
plt.suptitle('Velocity')

fig, ax = plt.subplots(4, 1, sharex=True)
for j in range(model.nq):
    ax[j].grid(True)
    ax[j].plot(t[:-1], u_guess[:, j], ls='--', lw = 2, c='r', label=fr'$\ddot q_{j}^g$')
    ax[j].plot(t[:-1], u_traj[i, :, j], lw = 2, c='g', label=fr'$\ddot q_{j}$')
    ax[j].plot(t[:-1], u_star[:, j], lw = 2, c='b', label=fr'$\ddot q_{j}^*$')
    ax[j].set_ylabel(fr'$\ddot q_{j}$')
    ax[j].legend()
ax[-1].set_xlabel('Time [s]')
plt.tight_layout()
plt.suptitle('Acceleration')

plt.show()

