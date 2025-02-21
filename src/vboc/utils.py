import os
import yaml
import numpy as np
import torch    
import argparse
import matplotlib.pyplot as plt


def dof_value(value):
    try:
        dof = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value} is not a valid integer")
    if not 1 <= dof <= 6:
        raise argparse.ArgumentTypeError(f"{dof} is not a valid number of degrees of freedom. Must be between 1 and 6")
    return dof

def horizon_value(value):
    try:
        horizon = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value} is not a valid integer")
    if not horizon > 0:
        raise argparse.ArgumentTypeError(f"{horizon} is not a valid horizon. Must be greater than 0")
    return horizon


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-s', '--system', type=str, default='z1',
                        help='Systems to test. Available: pendulum, double_pendulum, ur5, z1')
    parser.add_argument('-d', '--dofs', type=dof_value, default=4,
                        help='Number of desired degrees of freedom of the system')
    parser.add_argument('-b', '--build', action='store_true',
                        help='Build the code of the embedded controller')
    parser.add_argument('--horizon', type=horizon_value, default=45,
                        help='Horizon of the optimal control problem')
    parser.add_argument('-p', '--plot', action='store_true',
                        help='Plot the approximated viability kernel')
    parser.add_argument('-e', '--epochs', type=int, default=1000,
                        help='Number of epochs for training the neural network')
    parser.add_argument('-a', '--activation', type=str, default='gelu',
                        help='Activation function for the neural network')
    parser.add_argument('--alpha', type=float, default=10.0,
                        help='Alpha parameter for the NN safety factor')
    return vars(parser.parse_args())


class Parameters:
    def __init__(self, urdf_name):
        self.urdf_name = urdf_name
        # Define all the useful paths
        self.PKG_DIR = os.path.dirname(os.path.abspath(__file__))
        self.ROOT_DIR = os.path.join(self.PKG_DIR, '../..')
        self.CONF_DIR = os.path.join(self.ROOT_DIR, 'config/')
        self.DATA_DIR = os.path.join(self.ROOT_DIR, 'data/')
        self.GEN_DIR = os.path.join(self.ROOT_DIR, 'generated/')
        self.NN_DIR = os.path.join(self.ROOT_DIR, 'nn_models/' + urdf_name + '/')
        self.ROBOTS_DIR = os.path.join(self.ROOT_DIR, 'robots/')
        # Create directories if they do not exist
        if not os.path.exists(self.DATA_DIR):
            os.makedirs(self.DATA_DIR)
        if not os.path.exists(self.NN_DIR):
            os.makedirs(self.NN_DIR)
        self.robot_urdf = f'{self.ROBOTS_DIR}/{urdf_name}_description/urdf/{urdf_name}.urdf'

        parameters = yaml.load(open(self.ROOT_DIR + '/config.yaml'), Loader=yaml.FullLoader)

        self.prob_num = int(parameters['prob_num'])
        self.n_steps = int(parameters['n_steps'])
        self.cpu_num = int(parameters['cpu_num'])
        self.build = False
        
        self.N = int(parameters['N'])
        self.dt = float(parameters['dt'])
        self.alpha = int(parameters['alpha'])

        self.solver_type = 'SQP'
        self.solver_mode = parameters['solver_mode']
        self.nlp_max_iter = int(parameters['nlp_max_iter'])
        self.qp_max_iter = int(parameters['qp_max_iter'])
        self.alpha_reduction = float(parameters['alpha_reduction'])
        self.alpha_min = float(parameters['alpha_min'])
        self.levenberg_marquardt = float(parameters['levenberg_marquardt'])

        self.state_tol = float(parameters['state_tol'])
        self.cost_tol = float(parameters['cost_tol'])
        self.globalization = 'MERIT_BACKTRACKING'

        self.learning_rate = float(parameters['learning_rate'])
        self.weight_decay = float(parameters['weight_decay'])
        self.batch_size = int(parameters['batch_size'])
        self.beta = float(parameters['beta'])
        self.train_ratio = float(parameters['train_ratio'])
        self.val_ratio = float(parameters['val_ratio'])
        self.hidden_size = int(parameters['hidden_size'])
        self.hidden_layers = int(parameters['hidden_layers'])

        # For cartesian constraint
        self.obs_flag = bool(parameters['obs_flag'])
        self.frame_name = 'gripperMover'            # only for z1


class Sine(torch.nn.Module):
    def __init__(self, alpha=1.):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return torch.sin(self.alpha * x)
    

# Define the obstacles (for z1)
ee_radius = 0.075
obs = dict()
obs['name'] = 'floor'
obs['type'] = 'box'
obs['dimensions'] = [2, 2, 1e-3]
obs['color'] = [0, 0, 1, 1]
obs['position'] = np.array([0., 0., 0.])
obs['transform'] = np.eye(4)
obs['bounds'] = np.array([ee_radius, 1e6])      # lb , ub
obstacles = [obs]

obs = dict()
obs['name'] = 'ball'
obs['type'] = 'sphere'
obs['radius'] = 0.12
obs['color'] = [0, 1, 1, 1]
obs['position'] = np.array([0.6, 0., 0.12])
T_ball = np.eye(4)
T_ball[:3, 3] = obs['position']
obs['transform'] = T_ball
obs['bounds'] = np.array([(ee_radius + obs['radius']) ** 2, 1e6])     
obstacles.append(obs)

nls = {
    'relu': torch.nn.ReLU(),
    'elu': torch.nn.ELU(),
    'tanh': torch.nn.Tanh(),
    'sine': Sine(),
    'gelu': torch.nn.GELU(approximate='tanh'),
    'silu': torch.nn.SiLU()
}

CUSTOM_PARAMS = {
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'lines.linewidth': 6,
    'lines.markersize': 12,
    'patch.linewidth': 2,
    'axes.grid': True,
    'axes.labelsize': 35,
    'font.family': 'serif',
    'font.size': 30,
    'text.usetex': True,
    'legend.fontsize': 20,
    'legend.loc': 'best',
    'figure.figsize': (10, 7),
    'figure.facecolor': 'white',
    'grid.linestyle': '-',
    'grid.alpha': 0.7,
    'savefig.format': 'pdf'
}

def apply_rc_params():
    plt.rcParams.update(CUSTOM_PARAMS)