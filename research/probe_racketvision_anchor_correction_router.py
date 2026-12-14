"""Exploratory held-clip router for raw vs sparse-anchor residual correction."""

from __future__ import annotations

import argparse, json, math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


SPORTS = {"badminton": 0, "tabletennis": 1, "tennis": 2}


def rows(root):
    info=json.loads((root/'annotations/dataset_info.json').read_text())
    split_of={int(u):s for s,us in info['splits'].items() for u in us}
    out=[]
    for c in info['clips']:
        uid,sport,match,rnd=int(c['clip_uid']),c['sport'],c['match_id'],c['round_id']
        ann=json.loads((root/'annotations/clip_annot'/f'{uid}.json').read_text())['annotation']
        tr=pd.read_csv(root/sport/'interp_ball'/match/rnd/'results.csv')
        labels=sorted([(int(f),*o['ball']) for f,o in ann.items()])
        for fold in (0,1):
            support=[]
            for f,vis,x,y in labels[fold::2]:
                if int(vis) and f<len(tr) and int(tr.iloc[f].Visibility):
                    support.append((f,np.array([x-float(tr.iloc[f].X),y-float(tr.iloc[f].Y)])))
            if len(support)<2: continue
            sf=np.array([z[0] for z in support]); sr=np.stack([z[1] for z in support])
            for f,vis,x,y in labels[1-fold::2]:
                if not int(vis) or f>=len(tr) or not int(tr.iloc[f].Visibility): continue
                k=int(np.searchsorted(sf,f)); li=max(0,k-1); ri=min(len(sf)-1,k)
                left_f,right_f=int(sf[li]),int(sf[ri]); left_r,right_r=sr[li],sr[ri]
                corr=np.array([np.interp(f,sf,sr[:,j]) for j in range(2)])
                pred=tr.iloc[f][['X','Y']].to_numpy(float); gt=np.array([x,y],float)
                raw_e=float(np.linalg.norm(pred-gt)); corr_e=float(np.linalg.norm(pred+corr-gt))
                p0=tr.iloc[max(0,f-1)][['X','Y']].to_numpy(float); p1=tr.iloc[f][['X','Y']].to_numpy(float)
                p2=tr.iloc[min(len(tr)-1,f+1)][['X','Y']].to_numpy(float)
                v=p1-p0; acc=p2-2*p1+p0
                denom=np.linalg.norm(left_r)*np.linalg.norm(right_r)
                cos=float(np.dot(left_r,right_r)/denom) if denom else 0
                base=[np.linalg.norm(corr),f-left_f,right_f-f,right_f-left_f,
                      np.linalg.norm(left_r),np.linalg.norm(right_r),np.linalg.norm(left_r-right_r),cos,
                      np.linalg.norm(v),np.linalg.norm(acc),float(tr.iloc[f].Confidence)]
                onehot=[float(SPORTS[sport]==j) for j in range(3)]
                out.append({'uid':uid,'sport':sport,'split':split_of[uid],'base':base,'source':base+onehot,
                            'raw':raw_e,'corr':corr_e,'label':int(corr_e<raw_e)})
    return out


def summarize(items, key):
    by_clip=defaultdict(lambda:[[],[]])
    raw=[]; chosen=[]; interp=[]; oracle=[]
    for r in items:
        e=r[key]; raw.append(r['raw']); interp.append(r['corr']); chosen.append(e); oracle.append(min(r['raw'],r['corr']))
        by_clip[r['uid']][0].append(r['raw']); by_clip[r['uid']][1].append(e)
    return {'samples':len(items),'raw_mean_px':float(np.mean(raw)),'interpolation_mean_px':float(np.mean(interp)),
            'router_mean_px':float(np.mean(chosen)),'oracle_mean_px':float(np.mean(oracle)),
            'router_micro_improvement_vs_raw':1-float(np.mean(chosen))/float(np.mean(raw)),
            'router_clip_macro_raw_px':float(np.mean([np.mean(v[0]) for v in by_clip.values()])),
            'router_clip_macro_px':float(np.mean([np.mean(v[1]) for v in by_clip.values()])),
            'router_clip_macro_improvement_vs_raw':1-float(np.mean([np.mean(v[1]) for v in by_clip.values()]))/float(np.mean([np.mean(v[0]) for v in by_clip.values()])),
            'clips':len(by_clip)}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    data=rows(a.root); train=[r for r in data if r['split']!='test']; test=[r for r in data if r['split']=='test']
    result={}
    for mode in ('base','source'):
        model=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,l2_regularization=1,random_state=42)
        model.fit(np.asarray([r[mode] for r in train]),np.asarray([r['label'] for r in train]))
        pred=model.predict(np.asarray([r[mode] for r in test]))
        for r,use in zip(test,pred): r[mode+'_chosen']=r['corr'] if use else r['raw']
        result[mode+'_router']={'overall':summarize(test,mode+'_chosen')}
        for sport in SPORTS: result[mode+'_router'][sport]=summarize([r for r in test if r['sport']==sport],mode+'_chosen')
    loso={}
    for held in SPORTS:
        tr=[r for r in train if r['sport']!=held]; te=[r for r in test if r['sport']==held]
        model=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,l2_regularization=1,random_state=42)
        model.fit(np.asarray([r['base'] for r in tr]),np.asarray([r['label'] for r in tr]))
        pred=model.predict(np.asarray([r['base'] for r in te]))
        for r,use in zip(te,pred): r['loso_chosen']=r['corr'] if use else r['raw']
        loso[held]=summarize(te,'loso_chosen')
    result['leave_one_sport_out_base_router']=loso
    output={'protocol':'train metadata train+val clips; evaluate metadata test clips; alternating anchors; test aggregate was previously observed, so exploratory','train_rows':len(train),'test_rows':len(test),'results':result}
    a.output.write_text(json.dumps(output,indent=2),encoding='utf-8');print(json.dumps(output,indent=2))

if __name__=='__main__':main()
