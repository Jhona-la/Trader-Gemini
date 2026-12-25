import glob,collections
import numpy as np
R=collections.defaultdict(lambda:np.zeros(3)); por={}
for f in sorted(glob.glob('sal_B/*.csv')):
    s=f.split('/')[-1][:-4]; 
    for l in open(f):
        c=l.strip().split(',')
        if c[0]=='D':
            q,d,r,nm,n,x,x2,cr,sp,sg=int(c[1]),int(c[2]),int(c[3]),c[4],int(c[5]),*map(float,c[6:])
            if n: R[(q,r,nm)]+=[x,n,cr]; por[(s,q,r,nm)]=x/n
        if c[0]=='M': print(s,'USDT USDC libro'.split()[int(c[1])],'tick',c[2],'dinero %.0f M'%(float(c[3])/1e6),'ops',c[4],'seg con op %.2f'%float(c[5]),'hueco pb %.2f'%float(c[6]))
print()
S=sorted({k[0] for k in por})
print('%-14s %9s %12s %12s %8s'%('forma','regla','reconstruido','libro real','dif'))
for nm in ('cruzar','pegada1800','osc1800','pegada300','osc300'):
    for r in (0,1):
        a=[por[(s,1,r,nm)] for s in S if (s,1,r,nm) in por and (s,2,r,nm) in por]; b=[por[(s,2,r,nm)] for s in S if (s,1,r,nm) in por and (s,2,r,nm) in por]
        if a: d=np.array(a)-b; print('%-14s %9s %12.2f %12.2f %+8.2f  (peor contrato-día %+.2f, media abs %.2f, n %d)'%(nm,['operaciones','libro'][r],np.mean(a),np.mean(b),d.mean(),d[np.argmax(abs(d))],abs(d).mean(),len(d)))
