# Draws a layout with the colors of the SkyWater kit:
#   klayout -zz -rd gds=chip.gds -rd png=chip.png -r picture.py
import glob
import os

import pya

view = pya.LayoutView()
view.load_layout(gds)  # noqa: F821, set by -rd
for root in (os.environ.get("PDK_ROOT", ""), os.path.expanduser("~/.ciel")):
    # Without PDK_ROOT the pattern would search the whole disk.
    found = root and glob.glob(f"{root}/**/sky130A/libs.tech/klayout/tech/sky130A.lyp", recursive=True)
    if found:
        view.load_layer_props(found[0])
        break
# Only the wires and the transistors: the implant and marker layers
# cover the whole chip in one color.
shown = {(65, 20), (66, 20), (67, 20), (68, 20), (69, 20), (70, 20), (71, 20), (72, 20)}
it = view.begin_layers()
while not it.at_end():
    node = it.current()
    node.visible = (node.source_layer, node.source_datatype) in shown
    it.next()
view.max_hier()
view.zoom_fit()
view.save_image(png, 2400, 2400)  # noqa: F821
