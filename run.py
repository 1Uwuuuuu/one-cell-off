from pathlib import Path
import numpy as np, csv, sys
f=Path('digits.csv.gz')
if not f.exists():
 import sklearn
 f=Path(sklearn.__file__).parent/'datasets/data/digits.csv.gz'
a=np.loadtxt(f,delimiter=',')
X=a[:,:64]; y=a[:,64].astype(int)
pilot='--pilot' in sys.argv
folds=np.array_split(np.random.default_rng(42).permutation(len(y)),5)
names=['black','mean','mean-shift','omit','omit-shift','intersection','union']
def cases(s):
 grid=np.arange(64).reshape(8,8)
 blocks={(i,j):grid[i:i+s,j:j+s].ravel() for i in range(9-s) for j in range(9-s)}
 return [(m,n) for (i,j),m in blocks.items() for (r,c),n in blocks.items() if abs(i-r)+abs(j-c)==1]
def trial(z,b,l,mu,s):
 def pred(q,mask=None):
  w=np.ones(64)
  if mask is not None:w[mask]=0
  score=(np.sum(b*b*w,axis=1)-2*np.einsum('ik,jk->ij',q*w,b))
  assert np.isfinite(score).all()
  if pilot:
   direct=np.sum(((b-q[0])**2)*w,1)
   assert np.allclose(score[0]+sum(q[0]**2*w),direct,atol=1e-8)
  return l[score.argmin(1)]
 C=cases(s)
 assert len(C)==4*(9-s)*(8-s)
 out=[]
 for m,n in C:
  q=z.copy();q[:,m]=0
  u=q.copy();u[:,m]=mu[m]
  v=q.copy();v[:,n]=mu[n]
  out.append([pred(q),pred(u),pred(v),pred(q,m),pred(q,n),pred(q,np.intersect1d(m,n)),pred(q,np.union1d(m,n))])
 assert np.array_equal(pred(z,np.array([],int)),pred(z))
 return np.array(out).transpose(1,2,0),pred(z)
with open('pilot.csv' if pilot else 'results.csv','w') as fp:
 w=csv.writer(fp);w.writerow(['model','size','rule','clean','avg','all','gap','lo','hi','shift_minus_black','fold0','fold1','fold2','fold3','fold4'])
 for model in ['NC','1NN']:
  for s in ([3] if pilot else [2,3,4]):
   pieces=[];clean=[];fold=[]
   for j,test in enumerate(folds):
    tr=np.setdiff1d(np.arange(len(y)),test)
    if pilot:test=test[:50]
    b=X[tr];l=y[tr];mu=b.mean(0)
    if model=='NC':b=np.array([b[l==i].mean(0) for i in range(10)]);l=np.arange(10)
    p,c=trial(X[test],b,l,mu,s)
    hit=p==y[test,None];pieces.append(hit);clean.extend(c==y[test]);fold.append(hit.mean((1,2)))
    if pilot:break
   h=np.concatenate(pieces,axis=1);acc=h.mean(2)*100
   if not pilot:
    ids=[i for i,(m,n) in enumerate(cases(s)) if n[0]-m[0]==1]
    assert len(ids)==(9-s)*(8-s)
    def interval(x):
     return [x.mean(),*np.percentile(np.random.default_rng(8).choice(x,(2000,len(x))).mean(1),[2.5,97.5])]
    with open("controls.csv","a" if model!="NC" or s!=2 else "w") as g:
     if model=="NC" and s==2:print("model,size,right_exact,right_shift,union_minus_intersection,lo,hi,interaction,loI,hiI",file=g)
     vals=[100*h[k][:,ids].all(1).mean() for k in [3,4]]
     print(model,s,*np.round(vals+interval(acc[6]-acc[5])+interval(acc[4]-acc[5]-acc[6]+acc[3]),4),sep=",",file=g)
   for k,name in enumerate(names):
    d=acc[k-1]-acc[k] if k in [2,4] else None
    stats=[] if d is None else [d.mean(),*np.percentile(np.random.default_rng(7).choice(d,(2000,len(d))).mean(1),[2.5,97.5]),(acc[k]-acc[0]).mean()]
    row=[model,s,name,*[round(x,4) for x in [np.mean(clean)*100,acc[k].mean(),100*h[k].all(1).mean()]],*[round(x,4) for x in stats],*(['']*4 if d is None else []),*np.round(np.array(fold)[:,k]*100,4)]
    w.writerow(row);print(*row[:10],flush=True)
