"""The measured cell layout: table, robot base plate and D455 stand, as one JSON record.

Owns `LAYOUT` (assets/layout.json, tracked) and `load_layout`, which reads it or the scene.json of a Gaussian cell
bundle (the same record plus an "appearance" block) and checks units and frame. It builds no geometry
(cell.scene does) and has no imports inside clab, so cell.workspace can read the table height from it.

    from clab.cell.layout import load_layout
    top_z = load_layout()["table"]["top_z"]      # [m] table top in iiwa_link_0

Metres, frame iiwa_link_0; a record with other units or another frame is refused.
"""

from __future__ import annotations

import json
from pathlib import Path

LAYOUT = Path(__file__).with_name("assets") / "layout.json"


def load_layout(folder: Path | None = None) -> dict:
    """The tracked cell layout, or a bundle's scene.json."""
    layout = json.loads((LAYOUT if folder is None else Path(folder) / "scene.json").read_text())
    if layout["units"] != "meters" or layout["frame"] != "iiwa_link_0":
        raise ValueError("cell layout must be metric in iiwa_link_0")
    return layout
