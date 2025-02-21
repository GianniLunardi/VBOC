import time 
import pickle
import random
import numpy as np
from multiprocessing import Pool
from urdf_parser_py.urdf import URDF
import adam 
from adam.numpy import KinDynComputations  
import torch
from vboc.utils import parse_args, Parameters, obstacles
from vboc.abstract import AdamModel
from vboc.controller import ViabilityController


def computeDataOnBorder(q, N_guess):
    controller.resetHorizon(N_guess)

    # Randomize the initial state
    d = np.array([random.uniform(-1, 1) for _ in range(model.nv)])

    # Set the initial guess
    x_guess = np.zeros((N_guess, model.nx))
    u_guess = np.zeros((N_guess, model.nu))
    x_guess[:, :nq] = np.full((N_guess, nq), q)

    d /= np.linalg.norm(d)
    controller.setGuess(x_guess, u_guess)

    # Solve the OCP
    x_star, _ = controller.solveVBOC(q, d, N_guess, n=N_increment, repeat=3)
    return x_star[0] if x_star is not None else None


def fixedVelocityDir(N_guess, n_pts=100):
    """ Compute data on section of the viability kernel"""
    sec_pts = []
    controller.resetHorizon(N_guess)
    for i in range(nq):
        print(f'Computing section {i}')
        q_grid = np.linspace(model.x_min[i], model.x_max[i], n_pts)
        q_grid = np.tile(q_grid, 2)
        x_sec = np.empty((0, model.nx)) * np.nan 
        for j in range(n_pts * 2):
            q_try = (model.x_max[:nq] + model.x_min[:nq]) / 2
            q_try[i] = q_grid[j]
            x_try = np.hstack([q_try, np.zeros(nq)])
            
            if not controller.checkCollision(x_try):
                continue
            # x_init = np.vstack([x_init, x_try])
            x_guess = np.zeros((N_guess, model.nx))
            u_guess = np.zeros((N_guess, model.nu))
            x_guess[:, :nq] = np.full((N_guess, nq), q_try)

            d = np.zeros(model.nv)
            d[i] = 1 if j < n_pts else -1

            controller.setGuess(x_guess, u_guess)
            x_star, status = controller.solveVBOC(q_try, d, N_guess, n=N_increment, repeat=5)
            if status == 0:
                print('\t Solved !')
                x_sec = np.vstack([x_sec, x_star[0]])
            else:
                print('\t Not solved !')
        sec_pts.append(x_sec)
    return sec_pts
    

start_time = time.time()
args = parse_args()
try:
    params = Parameters(args['system'])
except NameError:
    print('\nSystem not available!\n')
    exit()
 
params.build = args['build']
act = args['activation']

# Load the model of the robot
robot = URDF.from_xml_file(params.robot_urdf)
nq = args['dofs']
robot_joints = robot.joints[1:nq+1] if params.urdf_name == 'z1' else robot.joints[:nq]
joint_names = [joint.name for joint in robot_joints]
kin_dyn = KinDynComputations(params.robot_urdf, joint_names, robot.get_root())
kin_dyn.set_frame_velocity_representation(adam.Representations.BODY_FIXED_REPRESENTATION)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = AdamModel(params, nq)
controller = ViabilityController(model, obstacles)

N = args['horizon']
N_increment = 0
obs_string = '_obs' if params.obs_flag else ''

# # DATA GENERATION
# # Generate all the initial condition (training + test)
# if params.obs_flag:
#     i = 0
#     q_init = np.empty((0, nq)) 
#     while i < params.prob_num:
#         q_try = np.random.uniform(model.x_min[:nq], model.x_max[:nq])
#         x_try = np.hstack([q_try, np.zeros(nq)])
#         if controller.checkCollision(x_try):
#             q_init = np.vstack([q_init, q_try])
#             i += 1
# else:
#     # No obstacles --> random initial conditions inside the bounds
#     q_init = np.random.uniform(model.x_min[:nq], model.x_max[:nq], size=(params.prob_num, nq))

# print('Start data generation')
# with Pool(params.cpu_num) as p:
#     # inputs --> (initial random configuration, horizon)
#     res = p.starmap(computeDataOnBorder, [(q0, N) for q0 in q_init])

# x_data = np.vstack([x for x in res if x is not None])
# solved = len(x_data)
# print('Perc solved/numb of problems: %.2f' % (solved / params.prob_num * 100))
# print('Total number of points: %d' % len(x_data))
# np.save(f'{params.DATA_DIR}{nq}dof_vboc{obs_string}', x_data)

print('Generate fixed velocity direction points on a grid')
n_points = 100
x_fixed = fixedVelocityDir(N, n_points)
with open(f'{params.DATA_DIR}{nq}dof_sec{obs_string}.pkl', 'wb') as f:
    pickle.dump(x_fixed, f)

elapsed_time = time.time() - start_time
hours = int(elapsed_time // 3600)
minutes = int((elapsed_time % 3600) // 60)
seconds = int(elapsed_time % 60)
print(f'Elapsed time: {hours}:{minutes:2d}:{seconds:2d}')
