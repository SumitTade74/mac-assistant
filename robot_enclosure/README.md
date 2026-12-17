# Mickey: the robot's body

An original cartoon-mouse enclosure for the Buddy robot. The 3.2" screen is the face, with two round ears, a little nose that hides the mic hole, and a tilted stand.

![Mickey assembled](preview/assembled.png)

## Parts (`stl/`)

The parts are exported already turned to how they print. They need no supports.

| File | Size (mm) | Print |
|---|---|---|
| `fit_test.stl` | 116 × 104 × 6 | **Print this first** (about 20 min): just the front with the screen window. Press the screen in to check it fits before printing the full head. |
| `head.stl` | 116 × 104 × 71 | Face down on the plate, as exported. About 4–5 h. |
| `cover.stl` | 116 × 104 × 32 | Flat side down, as exported. |
| `ear_left.stl`, `ear_right.stl` | 60 × 79 × 8 | Flat, as exported. Try the inner-ear recess in a second colour (pink) using the AMS, or paint it. |
| `stand.stl` | 96 × 78 × 32 | As exported, tray on top. |

**Bambu Studio settings:** PLA, 0.2 mm layers, 3 walls, 15% infill. Turn on "Generate support" only if the slicer warns about the nose.

## Hardware
- **Cover screws:** 4 × M3 × 10 self-tapping screws. Or M3 machine screws, which cut their own thread in the 2.5 mm holes.
- **ESP32:** 2 small zip ties hold it on its posts.
- **Screen:** a few dots of hot glue, or thin foam tape, hold it in its frame.
- **Later:** a 40 mm speaker (glue it into the ring on the cover) and an INMP441 mic (fits the square pocket behind the nose, with its sound hole facing the pinhole).

## Assembly
1. Press the **screen** into the frame behind the window, picture side out. Fix it with hot glue at the corners of the PCB. Keep glue off the glass edge: the touch layer can register a press.
2. Set the **ESP32** on the two posts of the cover. Its pins point down toward the cover, and its **USB-C end** goes at the post with the gap. Then fix it with zip ties through the post holes.
3. Plug in the jumper wires. Route the USB cable out of the notch at the bottom of the cover.
4. Close the cover with the 4 screws.
5. Push the **ears** into the two slots on top. They lean outward by themselves. Add a drop of glue if they're loose.
6. Set the head into the **stand's tray**.

## Changing sizes

All sizes are settings at the top of `mickey.py`: screen glass and window, board sizes, the gap around parts (`CLEAR`), head size, ear shape and tilt, and stand angle. After changing them, run:

```bash
uv run --no-project --python 3.12 --with build123d python robot_enclosure/mickey.py
uv run --no-project --python 3.12 --with pyvista python robot_enclosure/render.py   # pictures
```

**Estimated sizes:** the screen and board sizes are typical values, not measured: shield 86 × 57.5 mm, glass 77 × 55 mm, ESP32 63 × 25.4 mm. If the fit test is tight or loose, change `GLASS_W`, `GLASS_H` or `CLEAR` and export again.
