import genesis as gs
import numpy as np
import cv2

gs.init(
    backend=gs.cpu,
)

scene = gs.Scene(
    show_viewer=True,
    show_FPS=False,
    vis_options=gs.options.VisOptions(show_cameras=True),
)

# -----------------------------
# Scene objects
# -----------------------------
plane = scene.add_entity(gs.morphs.Plane())

cube = scene.add_entity(
    gs.morphs.Box(
        size=(0.04, 0.04, 0.04),
        pos=(0.65, 0.0, 0.02),
    ),
    surface=gs.surfaces.Plastic(color=(1.0, 0.2, 0.2)),
)

franka = scene.add_entity(
    gs.morphs.MJCF(
        file="xml/franka_emika_panda/panda.xml"
    )
)

# -----------------------------
# Cameras
# -----------------------------
attached_cam = scene.add_camera(GUI=False)

T = np.eye(4)
Rx_180 = np.array([[1, 0, 0],
                   [0, -1, 0],
                   [0, 0, -1]])
T[:3, :3] = Rx_180
T[:3, 3] = np.array([0.05, 0.0, 0.0])

cam = scene.add_camera(
    res=(640, 480),
    pos=(3.5, 0.0, 3.5),
    lookat=(0, 0, 0.5),
    fov=30,
    GUI=False,
)

# -----------------------------
# Build scene
# -----------------------------
scene.build()

attached_cam.attach(franka.get_link("hand"), T)

attached_cam.start_recording()
cam.start_recording()

# -----------------------------
# Stable segmentation palette (FIXED)
# -----------------------------
MAX_IDS = 2048

seg_colors = np.zeros((MAX_IDS, 3), dtype=np.uint8)
for i in range(MAX_IDS):
    np.random.seed(i)
    seg_colors[i] = np.random.randint(0, 255, 3)

seg_colors[0] = np.array([0, 0, 0])  # background

# -----------------------------
# Helpers
# -----------------------------
def depth_to_vis(depth):
    depth = np.nan_to_num(depth)
    dmin, dmax = depth.min(), depth.max()
    depth = (depth - dmin) / (dmax - dmin + 1e-8)
    depth = (255 * (1.0 - depth)).astype(np.uint8)
    return cv2.cvtColor(depth, cv2.COLOR_GRAY2RGB)


def seg_to_vis(seg):
    seg = seg.astype(np.int32)
    return seg_colors[seg % MAX_IDS]


def make_frame(rgb, depth, seg):
    depth_v = depth_to_vis(depth)
    seg_v = seg_to_vis(seg)
    return np.hstack([rgb, depth_v, seg_v])


def write_video(frames, filename, fps=60):
    h, w = frames[0].shape[:2]

    writer = cv2.VideoWriter(
        filename,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )

    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))

    writer.release()


# -----------------------------
# Control setup
# -----------------------------
motors_dof = np.arange(7)
fingers_dof = np.arange(7, 9)

kp = np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100])
kv = np.array([450, 450, 350, 350, 200, 200, 200, 10, 10])
low = np.array([-87, -87, -87, -87, -12, -12, -12, -100, -100])
high = np.array([87, 87, 87, 87, 12, 12, 12, 100, 100])

franka.set_dofs_kp(kp)
franka.set_dofs_kv(kv)
franka.set_dofs_force_range(lower=low, upper=high)

end_effector = franka.get_link("hand")

# -----------------------------
# Buffers (ONE VIDEO PER CAMERA)
# -----------------------------
attached_frames = []
fixed_frames = []

# -----------------------------
# Motion planning
# -----------------------------
q_pre_grasp = franka.inverse_kinematics(
    link=end_effector,
    pos=np.array([0.65, 0.0, 0.25]),
    quat=np.array([0.0, 1.0, 0.0, 0.0]),
)

q_pre_grasp[-2:] = 0.04

path = franka.plan_path(
    qpos_goal=q_pre_grasp,
    num_waypoints=200,
)

# -----------------------------
# Execute trajectory
# -----------------------------
for waypoint in path:

    rgb_a, depth_a, seg_a, _ = attached_cam.render(
        rgb=True, depth=True, segmentation=True
    )
    rgb_f, depth_f, seg_f, _ = cam.render(
        rgb=True, depth=True, segmentation=True
    )

    attached_frames.append(make_frame(rgb_a, depth_a, seg_a))
    fixed_frames.append(make_frame(rgb_f, depth_f, seg_f))

    franka.control_dofs_position(waypoint)
    scene.step()

# settle
for _ in range(100):

    rgb_a, depth_a, seg_a, _ = attached_cam.render(
        rgb=True, depth=True, segmentation=True
    )
    rgb_f, depth_f, seg_f, _ = cam.render(
        rgb=True, depth=True, segmentation=True
    )

    attached_frames.append(make_frame(rgb_a, depth_a, seg_a))
    fixed_frames.append(make_frame(rgb_f, depth_f, seg_f))

    scene.step()

# -----------------------------
# Grasp
# -----------------------------
q_grasp = franka.inverse_kinematics(
    link=end_effector,
    pos=np.array([0.65, 0.0, 0.13]),
    quat=np.array([0.0, 1.0, 0.0, 0.0]),
)

franka.control_dofs_position(q_grasp[:-2], motors_dof)

for _ in range(100):

    rgb_a, depth_a, seg_a, _ = attached_cam.render(
        rgb=True, depth=True, segmentation=True
    )
    rgb_f, depth_f, seg_f, _ = cam.render(
        rgb=True, depth=True, segmentation=True
    )

    attached_frames.append(make_frame(rgb_a, depth_a, seg_a))
    fixed_frames.append(make_frame(rgb_f, depth_f, seg_f))

    scene.step()

# -----------------------------
# Close gripper
# -----------------------------
actions = np.array([-0.5, -0.5])
franka.control_dofs_force(actions, fingers_dof)

for _ in range(100):

    rgb_a, depth_a, seg_a, _ = attached_cam.render(
        rgb=True, depth=True, segmentation=True
    )
    rgb_f, depth_f, seg_f, _ = cam.render(
        rgb=True, depth=True, segmentation=True
    )

    attached_frames.append(make_frame(rgb_a, depth_a, seg_a))
    fixed_frames.append(make_frame(rgb_f, depth_f, seg_f))

    scene.step()

# -----------------------------
# Lift
# -----------------------------
q_lift = franka.inverse_kinematics(
    link=end_effector,
    pos=np.array([0.65, 0.0, 0.28]),
    quat=np.array([0.0, 1.0, 0.0, 0.0]),
)

franka.control_dofs_position(q_lift[:-2], motors_dof)

for _ in range(200):

    rgb_a, depth_a, seg_a, _ = attached_cam.render(
        rgb=True, depth=True, segmentation=True
    )
    rgb_f, depth_f, seg_f, _ = cam.render(
        rgb=True, depth=True, segmentation=True
    )

    attached_frames.append(make_frame(rgb_a, depth_a, seg_a))
    fixed_frames.append(make_frame(rgb_f, depth_f, seg_f))

    scene.step()

print("✅ Grasp and lift sequence complete")

# -----------------------------
# Save videos
# -----------------------------
write_video(attached_frames, "attached_debug_video.mp4", fps=60)
write_video(fixed_frames, "observe_debug_video.mp4", fps=60)

# optional raw RGB
attached_cam.stop_recording(
    save_to_filename="attached_rgb.mp4",
    fps=60,
)

cam.stop_recording(
    save_to_filename="observe_rgb.mp4",
    fps=60,
)
