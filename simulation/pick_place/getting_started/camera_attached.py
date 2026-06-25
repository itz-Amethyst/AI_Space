import genesis as gs
import numpy as np

gs.init(
    backend=gs.cpu,
)

scene = gs.Scene(
    show_viewer=True,
    show_FPS=False,
    vis_options=gs.options.VisOptions(show_cameras=True),
)

# 3. Add static and dynamic entities to the scene
# 3.1 Ground plane at z=0
plane = scene.add_entity(gs.morphs.Plane())

# 3.2 Small cube to grasp: a 4cm^3 box at (0.65, 0, 0.02)
cube = scene.add_entity(
    gs.morphs.Box(
        size=(0.04, 0.04, 0.04),  # x,y,z dimensions in meters
        pos=(0.65, 0.0, 0.02),  # initial position in world coords
    ),
    surface=gs.surfaces.Plastic(color=(1.0, 0.2, 0.2)),
)

# 3.3 Franka Panda robot loaded from MJCF file
franka = scene.add_entity(
    gs.morphs.MJCF(
        file="xml/franka_emika_panda/panda.xml"  # Path to MJCF/URDF file
    )
)


##### attach cam #### my thing :)
attached_cam = scene.add_camera(GUI=False)


T = np.eye(4)

# Define Rx 180° rotation matrix - rotates around the x-axis in the direction away from the robot
Rx_180 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])

T[:3, :3] = Rx_180

T[:3, 3] = np.array(
    [0.05, 0.0, 0.0]
)  # each link has a different wire frame which can be observed in the scene view window (press l)
# for the hand link the z axis goes out upward, and the x axis orthogonal to arm direction outward (foward in x direction)


##### fixed cam

cam = scene.add_camera(
    res=(640, 480),
    pos=(3.5, 0.0, 3.5),
    lookat=(0, 0, 0.5),
    fov=30,
    GUI=False,
)


# 4. Build the scene (allocates bodies, joints, viewer, etc.)
scene.build()


attached_cam.attach(franka.get_link("hand"), T)

attached_cam.start_recording()

cam.start_recording()


# 5. Identify DOF indices for arm motors (7) and gripper fingers (2)
motors_dof = np.arange(7)  # indices 0..6
fingers_dof = np.arange(7, 9)  # indices 7..8

# 6. Tune PD control gains and force limits for Franka
#    These values yield stable, responsive behavior on the Panda arm.
kp = np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100])
kv = np.array([450, 450, 350, 350, 200, 200, 200, 10, 10])
low = np.array([-87, -87, -87, -87, -12, -12, -12, -100, -100])
high = np.array([87, 87, 87, 87, 12, 12, 12, 100, 100])

franka.set_dofs_kp(kp)
franka.set_dofs_kv(kv)
franka.set_dofs_force_range(lower=low, upper=high)

# 7. Retrieve the end-effector link for IK
#    The link name 'hand' matches the MJCF definition of the Panda gripper palm.
end_effector = franka.get_link("hand")

# 8. Move to a pre-grasp pose using IK + motion planning
# 8.1 Solve IK for a pose 25cm above the cube, gripper oriented downwards
q_pre_grasp = franka.inverse_kinematics(
    link=end_effector,
    pos=np.array([0.65, 0.0, 0.25]),  # target position in world coords (m)
    quat=np.array([0.0, 1.0, 0.0, 0.0]),  # target orientation as (x,y,z,w) quaternion
)
# Open the gripper fingers slightly
q_pre_grasp[-2:] = 0.04

# 8.2 Plan a collision-free path to the IK solution
#      num_waypoints controls the smoothness & duration (~2s at dt=0.01)
path = franka.plan_path(
    qpos_goal=q_pre_grasp,
    num_waypoints=200,
)

# 8.3 Execute the planned trajectory
for waypoint in path:
    attached_cam.render()
    cam.render()
    # PD-controller will apply torques to follow `waypoint` joint targets
    franka.control_dofs_position(waypoint)
    scene.step()


# Wait a bit for the controller to converge on final pose
for _ in range(100):
    attached_cam.render()
    cam.render()
    scene.step()


# 9. Grasp the cube: descend, close fingers, lift
# 9.1 Descend to grasp height (13cm above ground)
q_grasp = franka.inverse_kinematics(
    link=end_effector,
    pos=np.array([0.65, 0.0, 0.13]),
    quat=np.array([0.0, 1.0, 0.0, 0.0]),
)
# Keep arm joints fixed, only move the 7 arm motors
franka.control_dofs_position(q_grasp[:-2], motors_dof)
for _ in range(100):
    attached_cam.render()
    cam.render()
    scene.step()

# 9.2 Close gripper with force control: apply -0.5N on each finger
#      Negative sign to pull inward
actions = np.array([-0.5, -0.5])
franka.control_dofs_force(actions, fingers_dof)
for _ in range(100):
    attached_cam.render()
    cam.render()
    scene.step()

# 9.3 Lift the cube up to 28cm height
desired_lift = np.array([0.65, 0.0, 0.28])
q_lift = franka.inverse_kinematics(
    link=end_effector, pos=desired_lift, quat=np.array([0.0, 1.0, 0.0, 0.0])
)
# Only move the arm motors to the lift pose
franka.control_dofs_position(q_lift[:-2], motors_dof)
for _ in range(200):
    attached_cam.render()
    cam.render()
    scene.step()

print("✅ Grasp and lift sequence complete")

attached_cam.stop_recording(save_to_filename="grasp_cube_attached_video.mp4", fps=60)

cam.stop_recording(save_to_filename="observe-grasp_cube_attached_video.mp4", fps=60)
