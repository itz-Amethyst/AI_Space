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
scene.build()
print("Franka arm is loaded with", franka.n_dofs, "degrees of freedom")
print("It has", franka.n_links, "links")


for i in range(1000):
    scene.step()
