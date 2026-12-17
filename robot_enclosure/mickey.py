"""Mickey: an original cartoon-mouse enclosure for the Buddy robot.

Holds the Waveshare 3.2" TFT Touch Shield (the face) and the ESP32-S3
DevKitC-1, with room for an INMP441 mic and a 40 mm speaker later.

  uv run --no-project --python 3.12 --with build123d python robot_enclosure/mickey.py
  uv run --no-project --python 3.12 --with pyvista python robot_enclosure/render.py

The first writes print-ready STL files to robot_enclosure/stl/, the second
draws pictures of them in robot_enclosure/preview/. All sizes are in mm. If a part measures
differently, change PART SIZES below and run it again.

Axes while modelling: X = width, Y = depth (front face at y=0, back at y=D),
Z = height. Exported parts are already turned to their print orientation.
"""

from pathlib import Path

from build123d import (Align, Axis, Box, Cylinder, Ellipse, Part, Pos,
                       RectangleRounded, Rot, Sphere, export_stl, extrude,
                       fillet, offset)

OUT = Path(__file__).parent
C, MIN, MAX = Align.CENTER, Align.MIN, Align.MAX

# ---------------------------------------------------------------- PART SIZES
# Display glass (LCD + resistive touch layer), landscape
GLASS_W, GLASS_H = 77.0, 55.0
ACTIVE_W, ACTIVE_H = 65.3, 49.0           # visible picture
SCREEN_Z = 0.0                            # screen centre above head centre
CLEAR = 0.5                               # gap around parts that slot in

ESP_L, ESP_W = 63.0, 25.4                 # ESP32-S3-DevKitC-1
ESP_X, ESP_Z = -8.0, -10.0                # board centre on the cover (USB end at +x)
ESP_POST_H = 26.0                         # board height above the cover: room for jumper plugs

SPEAKER_D = 40.0                          # round speaker, glued in a ring on the cover
SPEAKER_Z = 26.0
MIC_BOARD = 14.0                          # INMP441 breakout, behind the nose

# ------------------------------------------------------------------- HEAD
W, H, D = 116.0, 104.0, 66.0              # outside of the head
WALL = 2.6
R_SIDE = 22.0                             # roundness seen from the front
R_FRONT = 5.0                             # rounding of the front edge
BEZEL = 1.2                               # plastic in front of the glass
FRAME_DEPTH = 2.5                         # frame around the glass's edge
NOSE_Z, NOSE_R = -41.0, 7.0

EAR_W, EAR_H, EAR_T = 60.0, 54.0, 8.0     # oval ears
EAR_X = 32.0                              # ear slot distance from the centre line
EAR_TILT = 18.0                           # degrees outward
TAB_W, TAB_T, TAB_L = 14.0, 6.0, 14.0     # plug on the ear
SLOT_Y = 18.0                             # depth of the ear slots' front side

SCREW_PILOT = 2.5                         # M3 self-tapping screws into plastic
SCREW_HOLE = 3.4
SCREW_HEAD = 6.2
COVER_T = 3.0

STAND_TILT = 12.0                         # degrees the face looks up


def rounded_block(w, d, h, r_side, r_front):
    body = Box(w, d, h, align=(C, MIN, C))
    body = fillet(body.edges().filter_by(Axis.Y), r_side)
    return fillet(body.edges().group_by(Axis.Y)[0], r_front)


def along_y(radius, length):
    """A cylinder from y=0 to y=length."""
    return Rot(-90, 0, 0) * Cylinder(radius, length, align=(C, C, MIN))


def corner_posts():
    """Back-cover screw positions, tucked into the rounded corners."""
    inset = (R_SIDE - WALL - 4.3) / 2 ** 0.5
    cx, cz = W / 2 - R_SIDE + inset, H / 2 - R_SIDE + inset
    return [(sx * cx, sz * cz) for sx in (-1, 1) for sz in (-1, 1)]


def head() -> Part:
    outer = rounded_block(W, D, H, R_SIDE, R_FRONT)
    shell = offset(outer, amount=-WALL, openings=outer.faces().sort_by(Axis.Y)[-1])

    # nose: the outside half of a ball, with a pinhole for the mic
    nose = Pos(0, 1.5, NOSE_Z) * Sphere(NOSE_R) & Pos(0, -20, NOSE_Z) * Box(30, 20 + WALL, 30, align=(C, MIN, C))
    shell += nose
    shell -= Pos(0, -10, NOSE_Z) * along_y(0.9, 30)

    # screen: window in front, glass recessed into the wall, frame around it
    window = Pos(0, -10, SCREEN_Z) * Box(ACTIVE_W + 4, 20, ACTIVE_H + 4, align=(C, MIN, C))
    gw, gh = GLASS_W + 2 * CLEAR, GLASS_H + 2 * CLEAR
    frame = Pos(0, WALL, SCREEN_Z) * Box(gw + 3.2, FRAME_DEPTH, gh + 3.2, align=(C, MIN, C))
    shell += frame
    shell -= Pos(0, BEZEL, SCREEN_Z) * Box(gw, WALL + FRAME_DEPTH, gh, align=(C, MIN, C))
    shell -= window

    # mic pocket behind the nose
    ring = Pos(0, WALL, NOSE_Z) * Box(MIC_BOARD + 3.2, 2.0, MIC_BOARD + 3.2, align=(C, MIN, C))
    ring -= Pos(0, WALL - 1, NOSE_Z) * Box(MIC_BOARD + 0.6, 4.0, MIC_BOARD + 0.6, align=(C, MIN, C))
    shell += ring

    # back-cover screw posts, full depth so they print without support
    for x, z in corner_posts():
        shell += Pos(x, WALL, z) * along_y(4.3, D - WALL)
        shell -= Pos(x, D - 14, z) * along_y(SCREW_PILOT / 2, 15)

    # ear sockets: blocks under the top wall, joined to the front wall
    for sx in (-1, 1):
        shell += Pos(sx * EAR_X, WALL, H / 2 - WALL) * Box(
            TAB_W + 6, SLOT_Y + TAB_T + 4 - WALL, TAB_L + 2, align=(C, MIN, MAX))
        shell -= Pos(sx * EAR_X, SLOT_Y, H / 2 + 1) * Box(
            TAB_W + CLEAR, TAB_T + CLEAR, TAB_L + 1, align=(C, MIN, MAX))
    return shell


def back_outline(off=0.0):
    return RectangleRounded(W + 2 * off, H + 2 * off, R_SIDE + off)


def cover() -> Part:
    """Back cover lying flat, inside face up (print as is).
    Local x = head x, local y = head z, local z points into the head."""
    plate = extrude(back_outline(), COVER_T)
    lip = extrude(back_outline(-WALL - 0.3), 3.0) - extrude(back_outline(-WALL - 2.0), 3.0)
    plate += Pos(0, 0, COVER_T) * lip
    for x, z in corner_posts():
        plate -= Pos(x, z, COVER_T) * Cylinder(5.5, 4, align=(C, C, MIN))
        plate -= Pos(x, z, 0) * Cylinder(SCREW_HOLE / 2, 20)
        plate -= Pos(x, z, -0.01) * Cylinder(SCREW_HEAD / 2, 1.8, align=(C, C, MIN))

    # USB cable notch in the bottom edge
    plate -= Pos(0, -H / 2, 0) * Box(16, 18, 30)

    # speaker grille + ring to glue the speaker into
    pitch = 5.2
    for i in range(-3, 4):
        for j in range(-3, 4):
            if (i * pitch) ** 2 + (j * pitch) ** 2 < (SPEAKER_D / 2 - 4) ** 2:
                plate -= Pos(i * pitch, SPEAKER_Z + j * pitch, 0) * Cylinder(1.6, 20)
    ring = Cylinder(SPEAKER_D / 2 + 1.8, 4, align=(C, C, MIN)) - \
        Cylinder(SPEAKER_D / 2 + 0.4, 10, align=(C, C, MIN))
    plate += Pos(0, SPEAKER_Z, COVER_T) * ring

    # ESP32 posts: the board rests on its two ends (no pins there), plugs hang below
    end = ESP_L / 2 + CLEAR
    for sx in (-1, 1):
        post = Pos(ESP_X + sx * (end + 0.5), ESP_Z, COVER_T) * Box(
            7, ESP_W + 4, ESP_POST_H + 3, align=(C, C, MIN))
        post -= Pos(ESP_X + sx * (end - 1.5), ESP_Z, COVER_T + ESP_POST_H) * Box(
            3, ESP_W + CLEAR, 10, align=(C, C, MIN))                       # shelf
        post -= Pos(ESP_X + sx * (end + 0.5), ESP_Z, COVER_T + ESP_POST_H - 4) * Rot(90, 0, 0) * Cylinder(1.6, 40)  # zip tie
        if sx > 0:  # gap in the lip for the USB-C plug
            post -= Pos(ESP_X + end, ESP_Z, COVER_T + ESP_POST_H - 1) * Box(10, 13, 10, align=(C, C, MIN))
        plate += post

    # side air vents
    for sx in (-1, 1):
        for i in range(4):
            plate -= Pos(sx * 42, 4 + i * 7, 0) * Box(10, 3, 20)
    return plate


def ear(side: int) -> Part:
    """One ear lying flat, inner-ear recess facing up. side = -1 left, +1 right."""
    e = extrude(Ellipse(EAR_W / 2, EAR_H / 2), EAR_T)
    e -= Pos(0, 2, EAR_T - 1.6) * extrude(Ellipse(EAR_W / 2 - 9, EAR_H / 2 - 9), 3)
    e = Pos(0, -EAR_H / 2, 0) * Rot(0, 0, -side * EAR_TILT) * Pos(0, EAR_H / 2, 0) * e
    tab = Pos(0, -EAR_H / 2 - TAB_L - 12, 0) * Box(TAB_W, TAB_L + 12 + 6, TAB_T, align=(C, MIN, MIN))
    return e + tab


def stand() -> Part:
    """Base with a tilted tray the head sits in, higher at the front."""
    depth, top = 78.0, 24.0
    base = fillet(Box(W - 20, depth, 40, align=(C, C, MIN)).edges().filter_by(Axis.Z), 14)
    tilted = Pos(0, 0, top) * Rot(-STAND_TILT, 0, 0)
    base -= tilted * Box(400, 400, 100, align=(C, C, MIN))
    base -= tilted * Pos(0, 0, -4) * Box(W + 1, D + 1, 50, align=(C, C, MIN))  # 4 mm tray
    base -= Pos(0, depth / 2, 0) * Box(18, 30, 10, align=(C, C, MIN))          # cable channel
    return base  # solid on purpose: the slicer's infill keeps it light, and a hollow
                 # shell would need a large unsupported roof under the tray


def assembled() -> Part:
    parts = head()
    for sx in (-1, 1):
        tip = -EAR_H / 2 - TAB_L
        parts += Pos(sx * EAR_X, SLOT_Y + TAB_T, (H / 2 - TAB_L) - tip) * Rot(90, 0, 0) * ear(sx)
    parts += Pos(0, D, 0) * Rot(90, 0, 0) * cover()
    # sit the head in the stand's tray (the tray floor is 4 mm below its tilted top)
    on_stand = Pos(0, 0, 24) * Rot(-STAND_TILT, 0, 0) * Pos(0, 0, -4) * Pos(0, -D / 2, H / 2)
    return on_stand * parts + stand()


def main():
    stl, prev = OUT / "stl", OUT / "preview"
    stl.mkdir(exist_ok=True)
    prev.mkdir(exist_ok=True)
    parts = {
        "head": Rot(90, 0, 0) * head(),           # face down on the bed
        "cover": cover(),
        "ear_left": ear(-1),
        "ear_right": ear(1),
        "stand": stand(),
        "fit_test": Rot(90, 0, 0) * (head() & Box(W, BEZEL + WALL + FRAME_DEPTH, H, align=(C, MIN, C))),
    }
    for name, part in parts.items():
        export_stl(part, str(stl / f"{name}.stl"))
        s = part.bounding_box().size
        print(f"{name:10s} {s.X:6.1f} x {s.Y:6.1f} x {s.Z:6.1f} mm   volume {part.volume / 1000:5.1f} cm³")

    export_stl(assembled(), str(prev / "assembled.stl"))


if __name__ == "__main__":
    main()
