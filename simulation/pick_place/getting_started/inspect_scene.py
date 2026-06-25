
import genesis as gs


gs.init(backend=gs.gpu)

scene = gs.Scene(
    show_viewer=True,
    viewer_options=gs.options.ViewerOptions(
        res=(1280, 960),
        camera_pos=(2.5, -1.0, 1.5),
        camera_lookat=(0.0, 0.0, 0.4),
        camera_fov=40,
        max_FPS=60,
    ),
    vis_options=gs.options.VisOptions(show_world_frame=True, world_frame_size=0.3),
)

plane = scene.add_entity(gs.morphs.Plane())

franka = scene.add_entity(
    gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"),
)

cube = scene.add_entity(gs.morphs.Box(size=(1.04, 2.04, 0.04), pos=(0.5, 0.0, 0.08)), surface=gs.surfaces.Plastic(color=(1.0,0.2,0.2)))

scene.build()

joint_names = [
    "joint1", "joint2", "joint3", "joint4",
    "joint5", "joint6", "joint7",
    "finger_joint1", "finger_joint2",
]
print("Joint -> local DOF index")
for name in joint_names:
    joint = franka.get_joint(name)
    print(f" {name:16s} -> {joint.dofs_idx_local}")

end_effector = franka.get_link("hand")
print("\n End-effector link 'hand' is -> global index: ", end_effector.idx)

for i in range(200):
    scene.step()
    if i % 30 == 0:
        print(f" step {i:3d} | cube pos: {cube.get_pos()}")
