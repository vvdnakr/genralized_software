"""Defect detection (anomaly detection): learns the look of GOOD parts only.

Importing this package does NOT load PyTorch; that happens in the separate
model / training process (infer.py, train_worker.py)."""
KINDS = (("featcae", "FeatCAE (your method)"),
         ("patchcore", "PatchCore"),
         ("efficientad", "EfficientAD"))
KIND_NAME = dict(KINDS)
LEVELS = (1, 2, 3, 4)
LEVEL_NAME = {1: "Fast", 2: "Standard", 3: "Accurate", 4: "Maximum"}
