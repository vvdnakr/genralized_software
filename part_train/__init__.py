"""
part_train  -  "Part train" detection method of Vision Suite.

The operator teaches a part with real pictures of the area (region):
  1. capture 10+ shots of the part, turned and from different sides
  2. cut the part out (automatic, then corrected with a brush)
  3. optionally add pictures of the empty station (backgrounds)
  4. generate N realistic training pictures (synth.py)
  5. look through them, delete bad ones
  6. split train / val / test and write labels for the chosen model family
  7. train (on this PC or on Kaggle), export, quantize   [later steps]

Everything of one area lives in   <area dir>/part_train/
"""
from .project import PartProject, PT_DIRNAME  # noqa: F401

METHOD_PT = "part_train"
