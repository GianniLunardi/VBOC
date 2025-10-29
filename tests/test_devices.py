import numpy as np
import torch
from urdf_parser_py.urdf import URDF
import adam
from adam.pytorch import KinDynComputationsBatch
from vboc.parser import Parameters

# Default device --> GPU
torch.set_default_device('cuda')

params = Parameters('z1')

# Define the obstacles
ee_radius = 0.075
obs = dict()
obs['name'] = 'floor'
obs['type'] = 'box'
obs['dimensions'] = [2, 2, 1e-3]
obs['color'] = [0, 0, 1, 1]
obs['position'] = torch.tensor([0., 0., 0.])
obs['transform'] = torch.eye(4)
obs['bounds'] = torch.tensor([ee_radius, 1e6])      # lb , ub
obstacles = [obs]

obs = dict()
obs['name'] = 'ball'
obs['type'] = 'sphere'
obs['radius'] = 0.12
obs['color'] = [0, 1, 1, 1]
obs['position'] = torch.tensor([0.6, 0., 0.12])
T_ball = torch.eye(4)
T_ball[:3, 3] = obs['position']
obs['transform'] = T_ball
obs['bounds'] = torch.tensor([(ee_radius + obs['radius']) ** 2, 1e6])     
obstacles.append(obs)

robot = URDF.from_xml_file(params.robot_urdf)
nq = 4
robot_joints = robot.joints[1:nq + 1]
joint_names = [joint.name for joint in robot_joints]
kin_dyn = KinDynComputationsBatch(params.robot_urdf, joint_names, robot.get_root())
kin_dyn.set_frame_velocity_representation(adam.Representations.BODY_FIXED_REPRESENTATION)

n_samples = 5
H_b = torch.eye(4).repeat(n_samples, 1, 1).requires_grad_()
q0 = torch.tile(torch.tensor([0., np.pi/2, 0., 0.]), (n_samples, 1)).requires_grad_()
T_ee = kin_dyn.forward_kinematics(params.frame_name, H_b, q0[:, :nq])
t_loc = torch.tensor([0.035, 0., 0.])
ee = (T_ee[:, :3, 3] + torch.matmul(T_ee[:, :3, :3], t_loc)).unsqueeze(2)
print(ee)

print('Is the output tensor on the GPU?')
print(ee.is_cuda)
print('Type: ', ee.dtype)