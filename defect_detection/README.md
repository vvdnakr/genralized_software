# Defect detection (anomaly) - engine, Phase 1

Finds defects by learning the normal look of a region from GOOD pictures
only. A new picture gets an anomaly score and a heat map; above the region's
threshold it is NG. No defect marking is needed.

This is Phase 1: the **FeatCAE** engine (your own method, cleaned up and
corrected) plus a command-line tool. PatchCore and EfficientAD, the wizard,
and Kaggle training come next and plug into the same engine interface.

## Four levels (every engine will offer the same)
1 Fast - ResNet-18, runs on a CPU
2 Standard - ResNet-50
3 Accurate - Wide ResNet-50-2 (a GPU helps)
4 Maximum - Wide ResNet-50-2, bigger, needs a GPU

The software recommends a level from the PC (GPU -> level 3 and train here;
CPU-only -> level 1 and train the heavy levels on Kaggle). You can override it.

## Use it from the command line
Train one region on OK pictures (NG optional, only to set the threshold):

    python -m defect_detection.defect_cli train \
        --ok ok_folder --ng ng_folder --roi 120,80,300,260 \
        --engine featcae --level 1 --out my_model

Test:

    python -m defect_detection.defect_cli predict \
        --model my_model --images test_folder --roi 120,80,300,260 \
        --out results

`results/` gets an overlay per picture (heat map) and `results.json`
(OK/NG, score, how many times the limit).

## In code
    from defect_detection import make_engine, Engine
    eng = make_engine("featcae", level=1, device="auto")
    eng.fit(list_of_OK_bgr_images)
    eng.set_threshold(held_out_OK, ng_images_or_None, k=3.0)
    r = eng.judge(image)        # {'ok','score','threshold','ratio','heat'}
    eng.save("model"); Engine.load("model")

## What changed from the first script (same idea, better)
- runs on GPU or CPU (no hard .cuda())
- ResNet stops after layer3 (layer4 + the 1000-class head are not run)
- ImageNet normalisation, so the pretrained features are correct
- a fresh autoencoder per region (no weights carried between regions)
- the heat-map border is cut the same way for the threshold and the test
- the threshold comes from held-out OK pictures, not the training ones
- 1x1 bottleneck by default (better at small defects); 3x3 optional
- OK-only augmentation (small shift/turn/brightness/blur) for the "almost
  fixed" part; no fake defects
- no per-forward prints

## Needs
Python 3.9+, torch, torchvision, opencv-python, numpy. The first run
downloads the ResNet weights from download.pytorch.org - allow it once, or
the backbone starts untrained (works, but less accurate).

## Tested
On a CPU with drawn OK/NG parts (offscreen): training, threshold (OK only and
OK+NG), prediction, deterministic save/load, heat map on the defect, the CLI
train + predict. Not tested: the pretrained backbones (blocked here), a GPU,
real parts. Levels 2-4 use the same code with a heavier backbone.
