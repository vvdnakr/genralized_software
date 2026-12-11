"""
color_blob  -  "Colour blob" method of Vision Suite.

Finds glue, sealant, paint, grease or stains by their COLOUR inside a fixed
area (it moves with its parent object when the area is nested), and checks
the AREA of every blob.

The operator, in one window (like Part Train):
  1. takes 4-6 shots of the area (bright, darker, other parts - the
     variation production will have)
  2. marks the blob(s) in every shot (magic wand / brush; an "ignore" brush
     for screws, labels, glare)
  3. sets how much light and colour may change, glossy or not, and trains;
     a self-check (leave one shot out) measures every technique and Auto
     picks the fastest one that is accurate enough
  4. checks the taught blobs and sets the area limits of each one
  5. tests on the live camera

Everything of one area lives in   <area dir>/color_blob/
"""
from .project import CBProject, CB_DIRNAME  # noqa: F401

METHOD_CB = "color_blob"
