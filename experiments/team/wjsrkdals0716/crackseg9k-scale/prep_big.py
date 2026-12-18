"""CrackSeg9k (+ DeepCrack test) -> memmapped arrays for the large-scale sampling check.

train pool = CrackSeg9k official train.txt minus every DeepCrack image whose name is in the DeepCrack official test set
val        = ~8% of the train pool, split by source photo (crops of one photo never straddle train/val)
cs_test    = CrackSeg9k official test.txt (1,827 images, 400x400)
dc_test    = DeepCrack official test 237 at native 384x544 (team protocol: portrait rotated)
label      = uint8 0 background / 1 crack wider than 3 px / 2 thin crack (local width <= 3 px, team definition)
"""
import os, re, sys, json, subprocess, zipfile, collections
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.morphology import skeletonize
from multiprocessing import Pool

WORK = os.environ.get('BIG_WORK', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs'))  # Colab run: /content
R = os.path.join(WORK, 'cs9k'); os.makedirs(R, exist_ok=True)
FILES = {'Final-Dataset-Vol1.zip': 10273101, 'Final-Dataset-Vol2.zip': 10273100}


def sh(c):
    print('+', c, flush=True); subprocess.run(c, shell=True, check=True)


def thin_mask(m):
    if not m.any():
        return np.zeros_like(m)
    dist = ndimage.distance_transform_edt(m); sk = skeletonize(m)
    if not sk.any():
        return m.copy()
    _, (iy, ix) = ndimage.distance_transform_edt(~sk, return_indices=True)
    return m & (2 * dist[iy, ix] - 1 <= 3)


def group(n):
    s = n.split('_')[0].split('-')[0]
    if s == 'DeepCrack':
        return 'DC_' + n[10:].split('-')[0]
    k = {'Rissbilder': 4, 'Volker': 4, 'CRACK500': 2, 'GAPS384': 2, 'noncrack': 1, 'a': 1, 'b': 1, 'c': 1, 'd': 1, 'h': 1}.get(s, 0)
    return '_'.join(n.split('_')[:len(n.split('_')) - k]) if k else n


IMDIR = {}
def load(n):
    im = Image.open(IMDIR[n]).convert('RGB'); lb = Image.open(f'{R}/Final-Dataset-Vol1/Final_Masks/Masks/{n}.png').convert('L')
    if im.size != (400, 400):
        im = im.resize((400, 400), Image.BILINEAR)
    if lb.size != (400, 400):
        lb = lb.resize((400, 400), Image.NEAREST)
    m = np.array(lb) > 127; th = thin_mask(m)
    return np.array(im), (m.astype(np.uint8) + th.astype(np.uint8))


def build(name, names):
    X = np.lib.format.open_memmap(f'{R}/{name}_x.npy', 'w+', np.uint8, (len(names), 400, 400, 3))
    Y = np.lib.format.open_memmap(f'{R}/{name}_y.npy', 'w+', np.uint8, (len(names), 400, 400))
    with Pool(os.cpu_count()) as p:
        for i, (x, y) in enumerate(p.imap(load, names, chunksize=16)):
            X[i], Y[i] = x, y
    X.flush(); Y.flush(); print(name, len(names), 'crack px %.4f thin px %.4f' % ((Y[:] > 0).mean(), (Y[:] == 2).mean()), flush=True)


if __name__ == '__main__':
    for f, fid in FILES.items():
        if not os.path.exists(f'{R}/{f}.ok'):
            sh(f'curl -s -L -A Mozilla/5.0 -o {R}/{f} https://dataverse.harvard.edu/api/access/datafile/{fid}')
            sh(f'cd {R} && unzip -q -o {f} && rm {f} && touch {f}.ok')
    for d in ['Final-Dataset-Vol1/Images', 'Final-Dataset-Vol2/Images-2']:
        for f in os.listdir(f'{R}/{d}'):
            IMDIR[f[:-4]] = f'{R}/{d}/{f}'
    rd = lambda f: [x[:-4] for x in open(f'{R}/Final-Dataset-Vol1/Final_Masks/{f}').read().split()]
    tr, te = rd('train.txt'), rd('test.txt')
    os.chdir(WORK)
    if not os.path.isdir(f'{WORK}/DeepCrack'):
        sh('git clone -q --depth 1 https://github.com/yhlleo/DeepCrack.git')
    if not os.path.isdir(f'{WORK}/data/test_img'):
        sh(f'unzip -q -o {WORK}/DeepCrack/dataset/DeepCrack.zip -d {WORK}/data')
    dct = sorted(f[:-4] for f in os.listdir(f'{WORK}/data/test_img'))
    excl = set('DeepCrack_' + n for n in dct)
    pool = [n for n in tr if n not in excl]
    rng = np.random.default_rng(0); val = set()
    bysrc = collections.defaultdict(set)
    for n in pool:
        bysrc[n.split('_')[0]].add(group(n))
    for s, gs in sorted(bysrc.items()):
        gs = sorted(gs); k = max(1, int(round(0.08 * len(gs)))) if len(gs) > 3 else 0
        val |= set(rng.choice(gs, k, replace=False)) if k else set()
    trn = [n for n in pool if group(n) not in val]; vl = [n for n in pool if group(n) in val]
    meta = dict(train=trn, val=vl, cs_test=te, dc_test=dct, n_excluded_dc=len(tr) - len(pool),
                groups_train=len(set(map(group, trn))), groups_val=len(set(map(group, vl))))
    json.dump(meta, open(f'{R}/meta.json', 'w'))
    print({k: (len(v) if isinstance(v, list) else v) for k, v in meta.items()}, flush=True)
    for name, ns in (('train', trn), ('val', vl), ('cs_test', te)):
        if not os.path.exists(f'{R}/{name}_y.npy'):
            build(name, ns)
    if not os.path.exists(f'{R}/dc_test_y.npy'):
        X, Y = [], []
        for n in dct:
            im = np.array(Image.open(f'{WORK}/data/test_img/{n}.jpg').convert('RGB')); lb = np.array(Image.open(f'{WORK}/data/test_lab/{n}.png').convert('L')) > 127
            if im.shape[0] > im.shape[1]:
                im, lb = np.rot90(im, 1).copy(), np.rot90(lb, 1).copy()
            X.append(im); Y.append(lb.astype(np.uint8) + thin_mask(lb).astype(np.uint8))
        np.save(f'{R}/dc_test_x.npy', np.stack(X)); np.save(f'{R}/dc_test_y.npy', np.stack(Y)); print('dc_test', len(X), flush=True)
    print('PREP DONE', flush=True)
