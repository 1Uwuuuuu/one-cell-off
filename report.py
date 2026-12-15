import numpy as np,csv
from pathlib import Path
a=list(csv.reader(open(Path(__file__).with_name('scores.csv'))))[1:]
b=np.array([int(r[-2]) for r in a]).reshape(3,2,5,5)/5.4
for x in b:
 for z in x:
    for r in [*z,z[1:].mean(0)]:print('%.2f (%.2f)'%(r.mean(),r.std(ddof=1)),end=' ')
    print()
