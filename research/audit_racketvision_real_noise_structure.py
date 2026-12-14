"""Measure confidence informativeness and temporal/source structure of real pseudo-label errors."""

from __future__ import annotations

import argparse, json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); a=ap.parse_args()
    info=json.loads((a.root/'annotations/dataset_info.json').read_text())
    store=defaultdict(lambda: defaultdict(list))
    clip_summary=defaultdict(list)
    for c in info['clips']:
        uid,sport,match,rnd=int(c['clip_uid']),c['sport'],c['match_id'],c['round_id']
        ann=json.loads((a.root/'annotations/clip_annot'/f'{uid}.json').read_text())['annotation']
        tr=pd.read_csv(a.root/sport/'interp_ball'/match/rnd/'results.csv').set_index('Frame')
        seq=[]
        for fs,obj in sorted(ann.items(), key=lambda z:int(z[0])):
            f=int(fs); vis,x,y=obj['ball']
            if int(vis)!=1 or f not in tr.index: continue
            row=tr.loc[f]
            if int(row.Visibility)<=0 or (float(row.X)==0 and float(row.Y)==0): continue
            resid=np.array([float(row.X)-float(x),float(row.Y)-float(y)])
            err=float(np.linalg.norm(resid)); conf=float(row.Confidence)
            store[sport]['error'].append(err); store[sport]['confidence'].append(conf)
            seq.append((f,resid,err))
        for (f1,r1,e1),(f2,r2,e2) in zip(seq,seq[1:]):
            if f2-f1<=15:
                store[sport]['successive_rx'].append((r1[0],r2[0])); store[sport]['successive_ry'].append((r1[1],r2[1]))
                denom=np.linalg.norm(r1)*np.linalg.norm(r2)
                if denom>0: store[sport]['successive_cos'].append(float(np.dot(r1,r2)/denom))
                store[sport]['catastrophic_pair'].append((e1>=50,e2>=50))
        if seq: clip_summary[sport].append(float(np.mean([z[2] for z in seq])))
    out={}
    for sport,s in sorted(store.items()):
        err=np.asarray(s['error']); conf=np.asarray(s['confidence']); bad=err>=50
        bins=[]
        for lo,hi in zip(np.linspace(0,1,6)[:-1],np.linspace(0,1,6)[1:]):
            m=(conf>=lo)&(conf<(hi if hi<1 else 1.00001))
            bins.append({'confidence_range':[lo,hi],'count':int(m.sum()),'mean_error_px':float(err[m].mean()) if m.any() else None,'bad50_rate':float(bad[m].mean()) if m.any() else None})
        pairs=np.asarray(s['catastrophic_pair'],bool)
        def corr(v):
            z=np.asarray(v,float); return float(np.corrcoef(z[:,0],z[:,1])[0,1]) if len(z)>2 else None
        out[sport]={
            'samples':len(err),'mean_error_px':float(err.mean()),'bad50_rate':float(bad.mean()),
            'spearman_confidence_vs_error':float(spearmanr(conf,err).statistic),
            'auroc_one_minus_confidence_for_error_ge_50':float(roc_auc_score(bad,1-conf)),
            'confidence_bins':bins,
            'successive_residual_x_pearson':corr(s['successive_rx']),
            'successive_residual_y_pearson':corr(s['successive_ry']),
            'successive_residual_direction_cosine_mean':float(np.mean(s['successive_cos'])),
            'p_bad_next_given_bad_now':float(pairs[pairs[:,0],1].mean()) if pairs[:,0].any() else None,
            'p_bad_next_given_good_now':float(pairs[~pairs[:,0],1].mean()) if (~pairs[:,0]).any() else None,
            'clip_mean_error_std_px':float(np.std(clip_summary[sport])),
        }
    result={'bad_definition':'human-visible and tracker-visible localization error >=50 px','sports':out}
    a.output.write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2))

if __name__=='__main__': main()
