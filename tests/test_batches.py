import numpy as np
import torch
from urdf_parser_py.urdf import URDF
import adam
from adam.pytorch import KinDynComputationsBatch
from vboc.parser import Parameters


params = Parameters('z1')

# Define the obstacles
ee_radius = 0.075
obs = dict()
obs['name'] = 'floor'
obs['type'] = 'box'
obs['dimensions'] = [2, 2, 1e-3]
obs['color'] = [0, 0, 1, 1]
obs['position'] = torch.Tensor([0., 0., 0.])
obs['transform'] = torch.eye(4)
obs['bounds'] = torch.Tensor([ee_radius, 1e6])      # lb , ub
obstacles = [obs]

obs = dict()
obs['name'] = 'ball'
obs['type'] = 'sphere'
obs['radius'] = 0.12
obs['color'] = [0, 1, 1, 1]
obs['position'] = torch.Tensor([0.6, 0., 0.12])
T_ball = torch.eye(4)
T_ball[:3, 3] = obs['position']
obs['transform'] = T_ball
obs['bounds'] = torch.Tensor([(ee_radius + obs['radius']) ** 2, 1e6])     
obstacles.append(obs)

robot = URDF.from_xml_file(params.robot_urdf)
nq = 4
robot_joints = robot.joints[1:nq + 1]
joint_names = [joint.name for joint in robot_joints]
kin_dyn = KinDynComputationsBatch(params.robot_urdf, joint_names, robot.get_root())
kin_dyn.set_frame_velocity_representation(adam.Representations.BODY_FIXED_REPRESENTATION)

H_b = np.eye(4)
q0 = np.array([0., np.pi/2, 0., 0.])

n_samples = 5

def ee_pos(x):
    batch_size = x.size()[0]
    H_b_batch = torch.eye(4).repeat(batch_size, 1, 1)
    # x_batch = torch.tensor(x).repeat(n_samples, 1)
    T_ee = kin_dyn.forward_kinematics(params.frame_name, H_b_batch, x[:, :nq])
    t_loc = torch.Tensor([0.035, 0., 0.])
    return (T_ee[:, :3, 3] + torch.matmul(T_ee[:, :3, :3], t_loc)).unsqueeze(2)

q0_batch = torch.Tensor([[0., -np.pi/2, 0., 0.],
                         [0., np.pi/4, np.pi/3, 0.],
                         [-np.pi/2, np.pi/4, 0., 0.],
                         [np.pi/2, -np.pi/4, 0., 0.],
                         [0., 0., 0., 0.]])

print(f'EE position: {ee_pos(q0_batch)}')
            

def distance_function(x):
    t_glob = ee_pos(x)
    g_func = torch.ones(x.size()[0], 1)
    for obs in obstacles:
        if obs['name'] == 'floor':
            g = t_glob[:, 2] - obs['bounds'][0]   
            # print(g)
            g_func *= torch.max(torch.zeros(1), g) ** 2
        elif obs['name'] == 'ball':
            g = torch.norm(t_glob - obs['position'].unsqueeze(1), dim=1) ** 2 - obs['bounds'][0]
            # print(g)
            g_func *= torch.max(torch.zeros(1), g) ** 2
    return g_func

print('Distance function:')
g_res = distance_function(q0_batch)
print(g_res)
