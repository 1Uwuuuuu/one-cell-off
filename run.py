#!/usr/bin/env python3
"""Reproduce One Cell Off: controlled mask-localization experiments, CPU only."""
import argparse, csv, gzip, hashlib, json, platform, time
from pathlib import Path
import numpy as np

OFFSETS = [(r,c) for r in (-1,0,1) for c in (-1,0,1) if (r,c)!=(0,0)]

def load_data(path):
    if path.exists():
        with gzip.open(path, 'rt') as f: a=np.loadtxt(f,delimiter=',')
        source=str(path); digest=hashlib.sha256(path.read_bytes()).hexdigest()
        x,y=a[:,:64]/16.,a[:,64].astype(int)
    else:
        from sklearn.datasets import load_digits
        d=load_digits();x,y=d.data/16.,d.target
        source='sklearn.datasets.load_digits (packaged; no download)';digest=None
    assert x.shape==(1797,64) and np.array_equal(np.unique(y),np.arange(10))
    return x,y,{'source':source,'source_sha256':digest,'array_sha256':hashlib.sha256(np.column_stack([x,y]).tobytes()).hexdigest()}

def stratified(ids,y,fraction,seed):
    rng=np.random.default_rng(seed);left=[];right=[]
    for c in range(10):
        q=rng.permutation(ids[y[ids]==c]);n=int(np.floor(len(q)*fraction))
        left.extend(q[:n]);right.extend(q[n:])
    return np.array(left),np.array(right)

def square(pos,side,offset=(0,0),dilation=0):
    grid=np.indices((8,8)).reshape(2,64)
    lo=pos+np.array(offset)-dilation;hi=pos+np.array(offset)+side+dilation
    return ((grid[0]>=lo[:,0,None])&(grid[0]<hi[:,0,None]) &
            (grid[1]>=lo[:,1,None])&(grid[1]<hi[:,1,None]))

def predict(z,excluded,reference,labels):
    v=(~excluded).astype(float)
    d=(z*z*v).sum(axis=1)[:,None]+np.einsum('if,jf->ij',v,reference*reference,optimize=False)-2*np.einsum('if,jf->ij',z*v,reference,optimize=False)
    assert np.isfinite(d).all()
    # Division by each query's visible count cannot change nearest-reference ranking.
    return labels[d.argmin(axis=1)]

def bootstrap(values,seed=831,replicates=2000):
    rng=np.random.default_rng(seed)
    means=np.array([values[rng.integers(0,len(values),len(values))].mean() for _ in range(replicates)])
    return [float(v) for v in np.quantile(means,[.025,.975])]

def self_check():
    p=np.array([[1,1],[3,3]]);m=square(p,3)
    for off in OFFSETS:
        s=square(p,3,off);d=square(p,3,off,1)
        assert np.all(m.sum(1)==9) and np.all(s.sum(1)==9)
        assert np.all(m<=d)
        assert np.array_equal((m&~s).sum(1),(s&~m).sum(1))
    rng=np.random.default_rng(9);z=rng.random((2,64));r=rng.random((7,64));lab=np.arange(7)
    brute=np.array([((r-a)**2)[:,~mask].sum(1).argmin() for a,mask in zip(z,m)])
    assert np.array_equal(brute,predict(z,m,r,lab))
    z2=z.copy();z2[m]=900
    assert np.array_equal(predict(z,m,r,lab),predict(z2,m,r,lab))
    return {'mask_area':'pass','dilation_covers_true_mask':'pass','leakage_equals_excess_area':'pass','distance_matches_brute_force':'pass','excluded_fill_invariance':'pass'}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=Path('digits.csv.gz'))
    ap.add_argument('--mode',choices=['pilot','full','check'],default='full')
    ap.add_argument('--out',type=Path,default=Path('results'));ap.add_argument('--seeds',default='0,1,2,3,4')
    args=ap.parse_args();t=time.time();args.out.mkdir(parents=True,exist_ok=True)
    checks=self_check();x,y,provenance=load_data(args.data)
    pilot,pool=stratified(np.arange(len(y)),y,.2,20261215)
    assert not set(pilot)&set(pool)
    if args.mode=='check':
        (args.out/'checks.json').write_text(json.dumps(checks,indent=2));print(checks);return
    seeds=[101] if args.mode=='pilot' else [int(s) for s in args.seeds.split(',')]
    ids=pilot if args.mode=='pilot' else pool
    rows=[];raw={};splitlog={};primary=[]
    for seed in seeds:
        train,test=stratified(ids,y,.7,seed);splitlog[str(seed)]={'train':train.tolist(),'test':test.tolist()}
        assert not set(train)&set(test)
        refs={'1nn':(x[train],y[train]),'centroid':(np.array([x[train][y[train]==c].mean(0) for c in range(10)]),np.arange(10))}
        raw[f's{seed}_test']=test;raw[f's{seed}_labels']=y[test]
        for model,(ref,lab) in refs.items():
            pred=predict(x[test],np.zeros((len(test),64),bool),ref,lab)
            raw[f's{seed}_{model}_clean']=pred
            rows.append(dict(seed=seed,model=model,side=0,fill='none',policy='clean',accuracy=float((pred==y[test]).mean()),n=len(test)))
        for side in [2,3]:
            rng=np.random.default_rng(9000+seed*10+side)
            pos=rng.integers(1,8-side,size=(len(test),2));m=square(pos,side)
            raw[f's{seed}_k{side}_positions']=pos
            for fill in ['black','mean']:
                z=x[test].copy();replacement=np.zeros(64) if fill=='black' else x[train].mean(0)
                z=np.where(m,replacement,z)
                for model,(ref,lab) in refs.items():
                    key=f's{seed}_{model}_k{side}_{fill}'
                    oracle=predict(z,m,ref,lab);blind=predict(z,np.zeros_like(m),ref,lab)
                    predictions={'oracle':oracle[:,None],'blind':blind[:,None]}
                    for policy in ['shift','union','intersection','dilate']:
                        arr=[]
                        for off in OFFSETS:
                            s=square(pos,side,off)
                            mask={'shift':s,'union':m|s,'intersection':m&s,'dilate':square(pos,side,off,1)}[policy]
                            arr.append(predict(z,mask,ref,lab))
                        predictions[policy]=np.stack(arr,axis=1)
                    for policy,pred in predictions.items():
                        raw[key+'_'+policy]=pred
                        rows.append(dict(seed=seed,model=model,side=side,fill=fill,policy=policy,accuracy=float((pred==y[test,None]).mean()),n=len(test)))
                    if model=='1nn' and side==3 and fill=='black':
                        diff=(oracle==y[test]).astype(float)-(predictions['shift']==y[test,None]).mean(1)
                        primary.append({'seed':seed,'oracle_minus_shift':float(diff.mean()),'image_bootstrap_95ci':bootstrap(diff,831+seed),'n':len(test)})
        print('completed seed',seed,flush=True)
    with (args.out/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    np.savez_compressed(args.out/'predictions.npz',**raw)
    metadata={'mode':args.mode,'seeds':seeds,'pilot_ids':pilot.tolist(),'analysis_pool_ids':pool.tolist(),'splits':splitlog,'offsets':OFFSETS,'primary':primary,'checks':checks,'provenance':provenance,'python':platform.python_version(),'numpy':np.__version__,'elapsed_seconds':time.time()-t,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'protocol':'Primary inference: seed 0, 1NN, 3x3 black fill; image-level paired bootstrap conditional on split and mask positions. Other splits overlap; no independent-seed significance.'}
    (args.out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({'primary':primary,'seconds':metadata['elapsed_seconds']}),flush=True)
if __name__=='__main__':main()
