# Defect detection - set up and use

## Install
1. Close Vision Suite and delete the old `defect_detection` program folder next to `ui_pyqt6_improved.py`. Do NOT delete anything inside `models`.
2. Copy everything of this zip next to `ui_pyqt6_improved.py`.
3. `python apply_defect_patch.py --check`, then `python apply_defect_patch.py`.
   With phase 3 already installed it says "already done" - that is right.
4. Start the program. In the scene builder: **How to find it -> Defect detection**.

It needs PyTorch + torchvision, the same as Part Train. The first training with a new level downloads its network once into `defect_weights/` (45 to 263 MB). For a PC without internet copy that folder from another PC.

To undo: rename the three `*.bak_defect` files back.

## Use
1. Draw and confirm the area, then **Open Defect detection**.
2. **Pictures**: 20 or more OK pictures of different good parts. NG pictures are optional, 5 or more help to check the limit.
3. **Variation**: how much good parts may differ. All example pictures must still look good.
4. **Train**: choose algorithm and level (star = suggested). All settings are filled in and can be changed (steps, batch, learning rate, picture size, network, ...); point at a field to see what it does. During the training: loss graph, score graph, time left, *Stop and save*, *Stop now*. Below: all trained models, what the result means, scores, result pictures.
5. **Limit**: OK dots left, NG dots right of the line.
6. **Make fast**: converter and quantization (ONNX, OpenVINO, TensorRT; FP32, FP16, INT8). Every version is built on this PC, checked with your pictures and timed. *Use this version* switches the scene to it.
7. **Test**, close, then **Test Detect** and **Save Area**.

### The graphs
- *Loss*: both lines should fall and become flat. Green going up again = too many steps or too few pictures.
- *Score of pictures it does not learn*: green = worst good picture, red = mildest NG picture. Red above green is what you want; needs NG pictures.

False NG in production: step 1, tab "Recent NG of production" -> "This is OK" -> train again.

## Train on Kaggle (free online NVIDIA card)
1. Step 3, "Train where" -> Kaggle. The account and token are the same as in Part Train. No account: press "No account? Guide". The Kaggle client is installed with `python install_training.py --kaggle`.
2. Start training. The pictures go into a PRIVATE data set of your Kaggle account, again only when they change. **Ask your customer / company first.**
3. You may close the window. Later: "Follow the last Kaggle run".
4. The model is downloaded, checked and timed on this PC. If scores differ a little from the Kaggle computer, the limit is set again for this PC.

The pretrained network is uploaded with the pictures, so Kaggle does not need internet for it. Kaggle ends a run after 12 hours; the training finishes by itself after 10.5 hours.

"Add everyday pictures" (EfficientAD) attaches the public Kaggle data set ImageNet mini, as the published method does. Check the ImageNet terms before commercial use.

## Fast version (ONNX) and stations without internet / PyTorch
After every training `model.onnx` is made and compared with PyTorch; the faster one is used. Needs `python install_training.py --deploy` (onnx, onnxruntime). "Measure again on this PC" does it again, for example after copying the model to another PC. More versions: step 5.

To use a trained model on another station copy its model folder (`models/heads/...`). With `model.onnx` in it the station only needs onnxruntime: no internet, no PyTorch, no `defect_weights`.

## Part rules
`<area>.defect` = score in % of the limit (100 = at the limit), `<area>.defects` = number of defect places.

## Which engine
| | FeatCAE | PatchCore | EfficientAD |
|---|---|---|---|
| Good for | all-round | few pictures, quick start | highest speed with an NVIDIA card |
| Station without NVIDIA card | level 1 | level 1 | slower than the others; use step 5 |
| Training without NVIDIA card | here or Kaggle | here | Kaggle |

## Good to know
- The area keeps its size. If you draw it larger or smaller, new pictures are needed.
- The model checks a scaled picture; the window shows the smallest defect size you can expect.
- When a part has moved, a strip at the area edge as wide as the movement is not checked. Draw the area a little larger than the part.
- Another area cannot sit inside a Defect detection area. A Defect detection area can sit inside an object of another area.
- Models trained with phase 3 still work; press "Measure again on this PC" for their ONNX file (EfficientAD: train again).
- Every problem (no model, area cut off, model error) is NG with the reason.

`teacher_small.pth` is from github.com/nelson1425/EfficientAD (Apache 2.0).
