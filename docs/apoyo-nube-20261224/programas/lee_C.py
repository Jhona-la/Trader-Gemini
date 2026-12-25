# Control C: el mismo programa con el libro reconstruido (q=1) y con el real (q=2), 22 días de contrato de 2024
import glob, numpy as np, os
from collections import defaultdict
D=defaultdict(dict)
for f in sorted(glob.glob('sal_C/*.csv')):
    for l in open(f):
        q,g,u,H,d,m,sn,s2,cr,gan,hm=l.strip().split(',')
        D[(g,u,H)][(os.path.basename(f),int(q))]=(int(m),float(sn),float(s2),int(cr))
print('variante        operaciones(rec,real)  neto/op rec  real  dif(rec-real) ± por día de contrato   cruza% rec real')
T=[]
for k in sorted(D):
    v=D[k]; fs=sorted({a for a,_ in v}); a=np.array([v[(f,1)] for f in fs]); b=np.array([v[(f,2)] for f in fs])
    na,nb=a[:,0].sum(),b[:,0].sum(); A,B=a[:,1].sum()/na,b[:,1].sum()/nb
    # error por remuestreo de días de contrato
    r=np.random.default_rng(1); e=[]
    for _ in range(2000):
        i=r.integers(0,len(fs),len(fs)); e.append(a[i,1].sum()/a[i,0].sum()-b[i,1].sum()/b[i,0].sum())
    T.append((A-B,np.std(e),na,nb)); print('%s %4s %5s  %6d %6d   %+6.2f %+6.2f   %+5.2f ± %.2f    %4.1f %4.1f'%(*k,na,nb,A,B,A-B,np.std(e),100*a[:,3].sum()/na,100*b[:,3].sum()/nb))
T=np.array(T); print('media de las 16 variantes: reconstruido menos real %+.2f pb por operación (peor variante %+.2f)'%(T[:,0].mean(),T[:,0].max()))
