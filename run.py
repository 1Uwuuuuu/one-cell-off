#!/usr/bin/env python3
"""Exact single-label intervention census for bundled UCI digits (NumPy only)."""
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np


def split_indices(y, seed):
    rng = np.random.default_rng(seed)
    train, test = [], []
    for digit in range(10):
        ids = rng.permutation(np.flatnonzero(y == digit))
        cut = int(np.floor(0.7 * len(ids)))
        train.extend(ids[:cut]); test.extend(ids[cut:])
    return np.sort(train), np.sort(test)


def predict(labels, neighbors):
    return (labels[neighbors, None] == np.arange(10)).sum(axis=1).argmax(axis=1)


def evaluate(X, y, train, test, ks, seed, out, sanity=False):
    # Float64 exactly represents all integer squared distances in this dataset.
    distance = ((X[test, None, :] - X[train][None, :, :]) ** 2).sum(axis=2)
    order = np.argsort(distance, axis=1, kind='stable')[:, :max(ks)]
    labels, truth = y[train], y[test]
    pairs = [(i, target) for i in range(len(train)) for target in range(10) if target != labels[i]]
    all_effects, summaries, mechanisms, verification = {}, [], [], []
    check_rng = np.random.default_rng(seed + 991)
    check_ids = set(check_rng.choice(len(pairs), min(32, len(pairs)), replace=False).tolist())
    with (out / f'flips_{seed}.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['seed','k','train_row','old_label','new_label','changed','harmed','helped','net_errors','wrong_to_wrong','exposure'])
        for k in ks:
            nn = order[:, :k]
            votes = (labels[nn, None] == np.arange(10)).sum(axis=1)
            clean = votes.argmax(axis=1)
            margins = np.sort(votes, axis=1)[:, -1] - np.sort(votes, axis=1)[:, -2]
            effects = np.zeros((len(pairs), 4), dtype=int)
            influence = np.bincount(nn.ravel(), minlength=len(train))
            max_for_test = np.zeros(len(test), dtype=bool)
            for pidx, (i, target) in enumerate(pairs):
                affected = np.flatnonzero(np.any(nn == i, axis=1))
                revised = votes[affected].copy()
                revised[:, labels[i]] -= 1
                revised[:, target] += 1
                pred = revised.argmax(axis=1)
                before, gt = clean[affected], truth[affected]
                changed = pred != before
                harmed = (before == gt) & (pred != gt)
                helped = (before != gt) & (pred == gt)
                effects[pidx] = [changed.sum(), harmed.sum(), helped.sum(), harmed.sum()-helped.sum()]
                max_for_test[affected[changed]] = True
                assert not np.any(changed & (margins[affected] > 2))
                if pidx in check_ids:
                    corrupted = labels.copy(); corrupted[i] = target
                    brute = predict(corrupted, nn)
                    updated = clean.copy(); updated[affected] = pred
                    assert np.array_equal(brute, updated)
                    assert int((brute != truth).sum() - (clean != truth).sum()) == effects[pidx, 3]
                    verification.append({'seed':seed,'k':k,'train_row':int(train[i]),'target':target,'passed':True})
                writer.writerow([seed,k,int(train[i]),int(labels[i]),target,*effects[pidx].tolist(),int((changed & (before!=gt) & (pred!=gt)).sum()),len(affected)])
            all_effects[k] = effects
            np.savez_compressed(out/f'predictions_{seed}_k{k}.npz',clean=clean,truth=truth,neighbor_global_ids=train[nn],votes=votes,margins=margins)
            if k == 1:
                assert np.array_equal(clean, labels[nn[:,0]])
                assert np.array_equal(effects[:,0], np.repeat(influence,9))
            by_train_harm = effects[:,1].reshape(len(train),9).sum(axis=1)
            total_harm = int(by_train_harm.sum())
            top10_share = float(np.sort(by_train_harm)[-int(np.ceil(.1*len(train))):].sum()/total_harm) if total_harm else None
            row = {'seed':seed,'k':k,'n_train':len(train),'n_test':len(test),'n_flips':len(pairs),
                   'clean_correct':int((clean==truth).sum()),'clean_accuracy':float((clean==truth).mean())}
            for j, name in enumerate(['changed','harmed','helped','net_errors']):
                row['mean_'+name] = float(effects[:,j].mean())
                row['max_'+name] = int(effects[:,j].max())
                row['mean_'+name+'_rate'] = float(effects[:,j].mean()/len(test))
            row['fraction_any_change'] = float((effects[:,0] > 0).mean())
            row['fraction_net_harm'] = float((effects[:,3] > 0).mean())
            row['worst_net_train_row'] = int(train[pairs[int(effects[:,3].argmax())][0]])
            row['worst_net_target'] = int(pairs[int(effects[:,3].argmax())][1])
            summaries.append(row)
            mechanisms.append({'seed':seed,'k':k,'margin_histogram':np.bincount(margins,minlength=k+1).tolist(),
                               'certified_margin_gt2':int((margins>2).sum()),'any_flip_vulnerable_test':int(max_for_test.sum()),
                               'influence_sizes':influence.tolist(),'max_influence':int(influence.max()),
                               'mean_influence':float(influence.mean()),'harm_by_train':by_train_harm.tolist(),'top10pct_harm_share':top10_share,'outside_neighborhood_changes':0})
    paired=[]
    for k in ks:
        delta=all_effects[k]-all_effects[1]
        paired.append({'seed':seed,'k':k,'mean_changed_difference_vs_1':float(delta[:,0].mean()),
                       'mean_harmed_difference_vs_1':float(delta[:,1].mean()),
                       'mean_net_errors_difference_vs_1':float(delta[:,3].mean()),
                       'fraction_changed_less_than_1':float((delta[:,0]<0).mean()),
                       'fraction_changed_equal_to_1':float((delta[:,0]==0).mean()),
                       'fraction_changed_greater_than_1':float((delta[:,0]>0).mean())})
    return summaries, mechanisms, paired, verification


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='digits.csv.gz')
    p.add_argument('--out',default='results')
    p.add_argument('--seeds',nargs='+',type=int,default=[20261215,20261216,20261217])
    p.add_argument('--ks',nargs='+',type=int,default=[1,3,5,9])
    p.add_argument('--sanity',action='store_true')
    args=p.parse_args(); start=time.perf_counter()
    assert 1 in args.ks and all(k>0 for k in args.ks)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    data=np.loadtxt(args.data,delimiter=','); X=data[:,:64]; y=data[:,64].astype(int)
    assert data.shape==(1797,65) and np.isfinite(data).all()
    assert np.array_equal(data[:,64],y) and set(y)==set(range(10))
    rows=[]; mechanisms=[]; paired=[]; verification=[]; splits={}
    for seed in args.seeds:
        train,test=split_indices(y,seed)
        if args.sanity: train=train[:80];test=test[:40]
        assert not np.intersect1d(train,test).size
        if not args.sanity: assert np.array_equal(np.sort(np.r_[train,test]),np.arange(len(y)))
        assert max(args.ks)<=len(train)
        splits[str(seed)]={'train':train.tolist(),'test':test.tolist()}
        a,b,c,d=evaluate(X,y,train,test,args.ks,seed,out,args.sanity)
        rows+=a;mechanisms+=b;paired+=c;verification+=d
        print(json.dumps({'seed':seed,'cells':a}),flush=True)
    for name, obj in [('summary',rows),('mechanisms',mechanisms),('paired',paired),('verification',verification),('splits',splits)]:
        (out/f'{name}.json').write_text(json.dumps(obj,indent=2)+'\n')
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    metadata={'data_sha256':hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
              'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'numpy':np.__version__,'python':platform.python_version(),'platform':platform.platform(),
              'seconds':time.perf_counter()-start,'seeds':args.seeds,'ks':args.ks,'sanity':args.sanity,
              'distance':'raw squared Euclidean','neighbor_tie':'lowest original row index',
              'vote_tie':'lowest digit','intervention':'each train row to each of 9 wrong labels, independently'}
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata),flush=True)

if __name__=='__main__': main()
