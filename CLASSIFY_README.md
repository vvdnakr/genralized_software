# Vision Suite - Classification areas (compare with master)

## Install
1. Close Vision Suite. Copy these files next to `ui_pyqt6_improved.py`:
   `classify_engine.py  classify_area.py  classify_ui.py  apply_classify_patch.py`
2. NVIDIA PC: install the CUDA build of PyTorch first (https://pytorch.org/get-started).
   Then: `pip install torch torchvision "timm>=1.0.20"`
3. `python apply_classify_patch.py --check`, then `python apply_classify_patch.py`
   (backups: `*.bak_cls`; if a file does not fit, nothing is changed)
4. Test the models on this PC:
   `python classify_engine.py resnet50 resnet101 dinov2_s14`
   Each line must start with OK. It also shows GPU / CPU and the time per picture.

Offline PC: run step 4 on a PC with internet, then copy the folder `classify_weights/`.

## Use
1. Draw and confirm the area. "How to find it" = **Classification (compare with master)**.
2. STEP 3 > **Classification**: drag over the object, **Add as OK master**.
   Add 3-5 different good parts. Known bad ones: **Add as NG object**.
3. Choose the model, press **Suggest threshold**, then **Test the area now** with good and bad parts.
4. **Use these settings** > Test Detect > Save Area.
5. Nested: after Test Detect press **Add Nested Detection**.

## OK / NG
OK = at least the threshold alike to one OK master AND more alike to OK than to every NG object
(by the margin you set). No master, a missing picture or a model error = NG with the reason.

| Setting | Use |
|---|---|
| Places that count | 25% least alike = normal; 10% = small defects; all = less strict |
| Picture size | 448 for small details (slower) |
| Object may move up to | the part is not always at the same place |
| Object may be turned | compares every angle: 2x, 4x or 12x slower |

Part rules / own conditions: `area.label`, `area.sim`, `area.ngsim` (0..1),
e.g. `area_1.label == 'cross screw' and area_1.sim > 0.9`

Force the device: environment variable `CLS_DEVICE=cpu` or `cuda`.
