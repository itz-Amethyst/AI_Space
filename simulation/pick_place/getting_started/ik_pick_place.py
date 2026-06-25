import numpy as np
import genesis as gs

gs.init(backend=gs.cpu)

scene = gs.Scene(
    show_viewer=True,
    viewer_options=gs.options.ViewerOptions(
        camera_pos=(2.0, -1.5, 1.5),
        camera_lookat=(0.4, 0.0, 0.1),
        camera_fov=35,
    ),
)

plane = scene.add_entity(gs.morphs.Plane())

franka = scene.add_entity(gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"))

cube_start = np.array([0.5, 0.0, 0.02])

cube = scene.add_entity(
    gs.morphs.Box(size=(0.04, 0.04, 0.04), pos=cube_start),
    surface=gs.surfaces.Plastic(color=(1.0, 0.2, 0.2)),
)

scene.build()
joint_names = [
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "joint7",
    "finger_joint1",
    "finger_joint2",
]

dofs_idx = [franka.get_joint(name).dof_idx_local for name in joint_names]
arm_dofs = dofs_idx[:7]
finger_dofs = dofs_idx[7:]

franka.set_dofs_kp(np.array([2000] * 7 + [200] * 2), dofs_idx)
franka.set_dofs_kv(np.array([200] * 7 + [20] * 2), dofs_idx)

franka.set_dofs_force_range(
    np.array([-87] * 7 + [-100] * 2),
    np.array([87] * 7 + [100] * 2),
    dofs_idx,
)

end_effector = franka.get_link("hand")

down_quat = np.array([0, 1, 0, 0])


def move_to(pos, quat=down_quat, steps=120):
    qpos = franka.inverse_kinematics(
        link=end_effector,
        pos=pos,
        quat=quat
    )

    target = qpos[:7]

    for _ in range(steps):
        franka.control_dofs_position(target, arm_dofs)
        scene.step()


def set_gripper(width, steps=80):
    franka.control_dofs_position(np.array([width, width]), finger_dofs)

    for _ in range(steps):
        scene.step()


print("1) Hover above cube")
move_to(cube_start + np.array([0, 0, 0.20]))
set_gripper(width=0.04)

print("2) Pre-grasp (align carefully)")
move_to(cube_start + np.array([0, 0, 0.06]))

for _ in range(50):
    scene.step()

print("3) Close gripper (grasp)")
set_gripper(width=0.0)

for _ in range(50):
    scene.step()

for _ in range(80):
    franka.control_dofs_position(np.array([0.0, 0.0]), finger_dofs)
    scene.step()

print("4) Lift object")
move_to(cube_start + np.array([0, 0, 0.25]))

for _ in range(50):
    scene.step()

print("5) Move to target")
target_pos = np.array([0.3, 0.3, 0.25])
move_to(target_pos)

print("6) Release")
set_gripper(width=0.04)

for _ in range(50):
    scene.step()

print("\nDone! Final cube position:", cube.get_pos())
