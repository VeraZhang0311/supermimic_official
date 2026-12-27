"""The locomotion teacher: motion tracking of walking, turning and standing clips on
the HOI robot (same collision model, solver, motors and action contract as the HOI
teacher), without an object."""

KINDS = ("stand", "turn", "forward", "backward", "side", "curve")
"""What a clip does, read from its root trajectory (``tools/hoi/build_loco_library.py``)."""
