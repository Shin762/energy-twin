"""The four places used in the building classifier (written by Claude, not an exercise).

x, y: tile number of the top-left tile at zoom 18. Each photo is 2x2 tiles = 512x512 pixels.
use : "train" = the AI learns from it / "valid" = for choosing settings / "test" = final comparison only
"""

PLACES = {
    "tsukuba": {"use": "train", "x": 233097, "y": 102865},
    "tama_center": {"use": "train", "x": 232596, "y": 103276},
    "port_island": {"use": "valid", "x": 229530, "y": 104127},
    "toyosu": {"use": "test", "x": 232859, "y": 103258},
}
