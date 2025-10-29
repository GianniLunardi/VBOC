import numpy as np
import adam
from tqdm import tqdm
from adam.numpy import KinDynComputations
from urdf_parser_py.urdf import URDF
from vboc.parser import Parameters


def gravity_compensation(q):
    return kin_dyn.gravity_term(H_b, q)[6:]


params = Parameters('z1')
robot = URDF.from_xml_file(params.robot_urdf)
nq = 4   
robot_joints = robot.joints[1:nq+1]
joint_names = [joint.name for joint in robot_joints]
kin_dyn = KinDynComputations(params.robot_urdf, joint_names, robot.get_root())
kin_dyn.set_frame_velocity_representation(adam.Representations.BODY_FIXED_REPRESENTATION)

m = 0 #1.
r = 0.02
h = 0.1
Ixx = 1 / 12 * m * (3 * r**2 + h**2)
Izz = 1 / 2 * m * r**2

kin_dyn.rbdalgos.model.links[params.frame_name].inertial.mass += m
kin_dyn.rbdalgos.model.links[params.frame_name].inertial.inertia.ixx += Ixx
kin_dyn.rbdalgos.model.links[params.frame_name].inertial.inertia.iyy += Ixx
kin_dyn.rbdalgos.model.links[params.frame_name].inertial.inertia.izz += Izz

joint_lower = np.array([joint.limit.lower for joint in robot_joints])
joint_upper = np.array([joint.limit.upper for joint in robot_joints])
joint_effort = np.array([joint.limit.effort for joint in robot_joints])

H_b = np.eye(4)
n = 10000
gc_vec = np.zeros((n, nq))
for i in tqdm(range(n)):
    q = np.random.uniform(joint_lower, joint_upper)
    gc_vec[i] = gravity_compensation(q)

print('Maximum gc for each joint:')
print(np.max(gc_vec, axis=0))
print('Minimum gc for each joint:')
print(np.min(gc_vec, axis=0))

# MAX
# [0. 19.364 8.2 2.787]
# MAX with payload
# [0. 27.3 12.7 5.1]


print('Maximum torque:\n', joint_effort)