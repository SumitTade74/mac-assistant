"""Draw preview pictures of the Mickey parts (run mickey.py first)."""

from pathlib import Path

import pyvista as pv

HERE = Path(__file__).parent
pv.OFF_SCREEN = True

# (file, picture, [direction from the part to the camera, ...]); z is up
FRONT_L, FRONT_R, BACK = (-0.6, -1, 0.35), (0.6, -1, 0.3), (0.7, 1, 0.45)
SHOTS = [
    ("preview/assembled.stl", "assembled.png", [FRONT_L, FRONT_R, BACK]),
    ("stl/cover.stl", "cover.png", [(0, -0.6, 1)]),
    ("stl/stand.stl", "stand.png", [FRONT_L]),
    ("stl/head.stl", "head_inside.png", [(0, -0.3, 1)]),
]


def shoot(stl: str, png: str, views) -> None:
    mesh = pv.read(HERE / stl)
    p = pv.Plotter(off_screen=True, shape=(1, len(views)), window_size=(520 * len(views), 520))
    for i, direction in enumerate(views):
        p.subplot(0, i)
        p.add_mesh(mesh, color="#e8705f", specular=0.2)
        p.set_background("white")
        p.view_vector(direction, viewup=(0, 0, 1))
        p.camera.zoom(1.1)
    p.screenshot(HERE / "preview" / png)


for args in SHOTS:
    shoot(*args)
    print("preview/" + args[1])
