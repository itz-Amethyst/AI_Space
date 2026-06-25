import numpy as np
import genesis as gs
 
gs.init(backend=gs.gpu)
 
scene = gs.Scene(show_viewer=True)
plane = scene.add_entity(gs.morphs.Plane())
franka = scene.add_entity(gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"))
scene.build()
 
joint_names = [
    "joint1", "joint2", "joint3", "joint4",
    "joint5", "joint6", "joint7",
    "finger_joint1", "finger_joint2",
]

dofs_idx = [franka.get_joint(name).dof_idx_local for name in joint_names]

franka.set_dofs_kp(
    kp=np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100]),
    dofs_idx_local=dofs_idx,
)
franka.set_dofs_kv(
    kv=np.array([450, 450, 350, 350, 200, 200, 200, 10, 10]),
    dofs_idx_local=dofs_idx,
)
franka.set_dofs_force_range(
    lower=np.array([-87, -87, -87, -87, -12, -12, -12, -100, -100]),
    upper=np.array([87, 87, 87, 87, 12, 12, 12, 100, 100]),
    dofs_idx_local=dofs_idx,
)

home_qpos = np.array([0.0, -0.6, 0.0, -2.2, 0.0, 2.0, 0.8, 0.04, 0.04])
default_pos = np.array([0.0, -0.0, 0.0, -0.0, 0.0, 0.0, 0.0, 0.00, 0.00])
finger_dofs = dofs_idx[-2:]

while True:
    print("moving to defined home pos")
    franka.control_dofs_position(home_qpos, dofs_idx)
    for _ in range(150):
        scene.step()

    print("Reached pose:", franka.get_dofs_position(dofs_idx))

    print("Closing gripper ...")
    franka.control_dofs_position(np.array([0.0, 0.0]), finger_dofs)
    for _ in range(100):
        scene.step()

    print("Opening gripper ...")
    franka.control_dofs_position(np.array([0.04, 0.04]), finger_dofs)
    for _ in range(100):
        scene.step()
    
    print("Doing hard reset")
    franka.control_dofs_position(default_pos, dofs_idx)
    for _ in range(100):
        scene.step()
