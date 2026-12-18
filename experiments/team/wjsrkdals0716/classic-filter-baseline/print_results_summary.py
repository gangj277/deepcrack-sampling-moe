
# usage: python print_results_summary.py <baseline --out dir>
import json, os, sys; D=sys.argv[1] if len(sys.argv)>1 else '.'; R=json.load(open(os.path.join(D,'results.json'),encoding='utf-8'))
print(R['best_method'])
for f,s in R['selected'].items(): print(f, s)
for m,t in R['test'].items():
    a=t['at_test_fpr_0p6']; v=t['val_fpr_matched']; o=t['own_val_f1']
    print(m, 'thin %.1f thick %.1f rec %.1f iou %.3f fpr %.4f band %.1f | 2px %.1f prec2 %.2f | valm thin %.1f thick %.1f iou %.3f tfpr %.4f vfpr %.4f | own thin %.1f tfpr %.4f iou %.3f'%(a['thin_recall']*100,a['thick_recall']*100,a['recall']*100,a['iou'],a['bg_fpr'],t['band']*100,a['thin_rec2']*100,a['prec2'],v['thin_recall']*100,v['thick_recall']*100,v['iou'],v['bg_fpr'],v['val_bg_fpr'],o['thin_recall']*100,o['bg_fpr'],o['iou']))
