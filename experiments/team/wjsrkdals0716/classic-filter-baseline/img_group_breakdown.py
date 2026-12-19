
# usage: python img_group_breakdown.py <baseline --out dir>
import numpy as np, json, os, sys
D=sys.argv[1] if len(sys.argv)>1 else '.'
R=json.load(open(os.path.join(D,'results.json'),encoding='utf-8')); n=R['per_image_test']['names']; L=np.load(os.path.join(D,'cache','labels.npz'))
for e in R['examples']:
    i=n.index(e); print(e, int(L['test_th'][i].sum()), int(L['test_y'][i].sum()))
cam=[i for i,x in enumerate(n) if x.startswith('IMG_')]; pi=R['per_image_test']['combo']
fp=np.array(pi['fp']); bg=np.array(pi['bg']); print('IMG_ fpr', fp[cam].sum()/bg[cam].sum(), 'others', np.delete(fp,cam).sum()/np.delete(bg,cam).sum())
tt=np.array(pi['thin_tp']); tn=np.array(pi['thin_n']); print('IMG_ thin', tt[cam].sum()/tn[cam].sum(), 'others', np.delete(tt,cam).sum()/np.delete(tn,cam).sum())
