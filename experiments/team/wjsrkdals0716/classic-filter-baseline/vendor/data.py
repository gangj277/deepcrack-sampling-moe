"""DeepCrack data under the team common protocol.

- official train 300 -> train 270 / validation 30 (fixed file list below), official test 237
- portrait images rotated 90 degrees counter-clockwise so every image is 384 x 544
- 8 fixed 256 x 256 tiles per training image (x in {0, 96, 192, 288}, y in {0, 128}) -> 2,160 tiles
- thin crack = crack pixel whose local width (2r - 1, r = centre-line distance to the boundary) is <= 3 px
"""
import os
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.morphology import skeletonize

VAL_NAMES = ("11118 11122-5 11123-6 11131 11134-2 11134-5 11135 11137 11138 11141-4 11151 11156 11162 11166-2 11168 "
             "11178-3 11178 11179-4 11184-1 11186 11187-1 11187-6 11188-2 7Q3A9060-2 7Q3A9064-10 7Q3A9064-14 7Q3A9064-4 "
             "IMG16 IMG33-18 IMG33-5").split()
TX, TY, T = (0, 96, 192, 288), (0, 128), 256


def load_pair(root, split, name):
    im = Image.open(os.path.join(root, f"{split}_img", name + ".jpg")).convert("RGB")
    lb = Image.open(os.path.join(root, f"{split}_lab", name + ".png")).convert("L")
    im, lb = np.array(im), np.array(lb) > 127
    if im.shape[0] > im.shape[1]:                       # portrait -> rotate 90 deg counter-clockwise
        im, lb = np.rot90(im, 1).copy(), np.rot90(lb, 1).copy()
    assert im.shape[:2] == (384, 544), (name, im.shape)
    return im, lb


def thin_mask(m):
    """crack pixels whose local width (2r-1) is <= 3 px"""
    if not m.any():
        return np.zeros_like(m)
    dist = ndimage.distance_transform_edt(m)
    sk = skeletonize(m)
    if not sk.any():
        return m.copy()
    _, (iy, ix) = ndimage.distance_transform_edt(~sk, return_indices=True)
    return m & (2 * dist[iy, ix] - 1 <= 3)


def load_dataset(root, cache):
    """Returns dict with training tiles (x, y, yth), validation images (vx, vy, vth) and test images (tx, ty, tth).
    Cached to `cache` (.npz) after the first call."""
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return {k: d[k] for k in d.files}
    names = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(root, "train_img")))
    train = [n for n in names if n not in set(VAL_NAMES)]
    assert len(train) == 270, len(train)
    xs, ys, ths = [], [], []
    for n in train:
        im, lb = load_pair(root, "train", n)
        th = thin_mask(lb)
        for y0 in TY:
            for x0 in TX:
                xs.append(im[y0:y0 + T, x0:x0 + T]); ys.append(lb[y0:y0 + T, x0:x0 + T]); ths.append(th[y0:y0 + T, x0:x0 + T])

    def full(split, ns):
        X, Y, TH = [], [], []
        for n in ns:
            im, lb = load_pair(root, split, n)
            X.append(im); Y.append(lb); TH.append(thin_mask(lb))
        return np.stack(X), np.stack(Y), np.stack(TH)

    vx, vy, vth = full("train", VAL_NAMES)
    tnames = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(root, "test_img")))
    tx, ty, tth = full("test", tnames)
    d = dict(x=np.stack(xs), y=np.stack(ys), yth=np.stack(ths), vx=vx, vy=vy, vth=vth, tx=tx, ty=ty, tth=tth,
             tnames=np.array(tnames))
    np.savez_compressed(cache, **d)
    return d
