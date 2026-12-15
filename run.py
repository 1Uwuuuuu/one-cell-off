import numpy as np, pathlib, csv
p=pathlib.Path(__file__).parent
f=p/'digits.csv.gz'
if not f.exists():
    import sklearn
    f=pathlib.Path(sklearn.__file__).parent/'datasets/data/digits.csv.gz'
a=np.loadtxt(f,delimiter=',')
X=np.pad(a[:,:64].reshape(-1,8,8),((0,0),(4,4),(4,4)))
y=a[:,64].astype(int)
i,j=np.indices((16,16))
def align(x,mode):
    if mode=='raw':return x
    v=x.sum((1,2),keepdims=True)
    def coord(t):
        d=(x*t).sum((1,2),keepdims=True)/v-7.5
        return t+(np.rint(d) if mode=='round' else d)
    u,w=coord(i),coord(j)
    r,c=np.floor(u).astype(int),np.floor(w).astype(int)
    return sum(x[np.arange(len(x))[:,None,None],(r+h)%16,(c+k)%16]*(1-abs(u-r-h))*(1-abs(w-c-k)) for h in range(2) for k in range(2))
predictions={}
with open(p/'scores.csv','w') as out:
    writer=csv.writer(out)
    writer.writerow(['seed','mode','crop','dy','dx','correct','total'])
    for mode in ['raw','round','linear']:
        train=align(X,mode)
        for crop in [0,1]:
            for dy,dx in [(0,0),(-1,0),(1,0),(0,-1),(0,1)]:
                x=np.roll(X,(dy,dx),(1,2))
                if crop:x*=((i>=4)&(i<12)&(j>=4)&(j<12))
                z=align(x,mode)
                for seed in range(5):
                    tr,te=np.split(np.random.default_rng(seed).permutation(len(y)),[1257])
                    m=np.array([train[tr[y[tr]==k]].mean(0) for k in range(10)])
                    pred=((z[te,None]-m)**2).sum((2,3)).argmin(1)
                    predictions[mode,crop,dy,dx,seed]=pred
                    writer.writerow([seed,mode,crop,dy,dx,(pred==y[te]).sum(),len(te)])
for edge in [X[:,4],X[:,11],X[:,:,4],X[:,:,11]]:
    print(100*(edge.sum(1)/X.sum((1,2))).mean())
for mode in ['raw','round','linear']:
    for crop in [0,1]:
        print(mode,crop,[sum(np.count_nonzero(predictions[mode,crop,d[0],d[1],s]!=predictions[mode,0,0,0,s]) for s in range(5)) for d in [(-1,0),(1,0),(0,-1),(0,1)]])
for (m,c,u,v,s),pred in predictions.items():
    if m=='raw':
        assert np.array_equal(pred,predictions[m,0,u,v,s])
