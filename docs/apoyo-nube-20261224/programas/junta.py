# Resultado del preregistro: coste por lado en USDT y en USDC, ahorro por contrato y día. junta.py DIR DIAS
import sys, json, numpy as np
from lee_nov import carga
D,I=carga(sys.argv[1]); dias=range(int(sys.argv[2])); regla=int(sys.argv[3]) if len(sys.argv)>3 else 0
B=sorted({k[0] for k in I if (k[0],1) in I}); TAR={0:(5.0,2.0),1:(4.0,0.0)}; SESGO={'cruzar':.16,'osc1800':.25,'pegada1800':.56,'pegada300':.49,'osc300':.29}
def coste(b,q,nm,d,igual=False):
    k=(b,q,d,0 if nm=='cruzar' else regla,nm)
    if k not in D: return None
    n,s,_,cr,_,_=D[k]; ta,ma=TAR[0 if igual else q]; return (s+ta*cr+ma*(n-cr))/n, cr/n
R={}
for nm in ('cruzar','osc1800','pegada1800'):
    for b in B:
        u=[coste(b,0,nm,d) for d in dias]; c=[coste(b,1,nm,d) for d in dias]; cs=[coste(b,1,nm,d,True) for d in dias]
        ok=[i for i in range(len(u)) if u[i] and c[i]]
        if len(ok)<10: continue
        U=np.array([u[i][0] for i in ok]); C=np.array([c[i][0] for i in ok]); CS=np.array([cs[i][0] for i in ok]); e=U-C-SESGO[nm]
        R[(nm,b)]=dict(u=U.mean(),c=C.mean(),libro=(CS-U).mean(),ah=e.mean(),t=e.mean()/(e.std(ddof=1)/len(e)**.5),cru=np.mean([u[i][1] for i in ok]),crc=np.mean([c[i][1] for i in ok]),n=len(ok),dia=dict(zip([dias[i] for i in ok],e)))
if __name__=='__main__':
    print('contrato        dinero/día M (USDT, USDC, %)   ops/s viva%%   hueco pb (T, C) | osc: USDT  USDC  ahorro   t  cruza%% (T,C) | cruzar: USDT USDC ahorro')
    for b in sorted(B,key=lambda b:-I[(b,1)]['dinero']):
        i,j=I[(b,0)],I[(b,1)]; o,x=R.get(('osc1800',b)),R.get(('cruzar',b))
        if not o: continue
        print('%-9s %8.0f %7.0f %5.1f%%  %5.1f%%  %6.2f %6.2f | %5.2f %5.2f %+5.2f %6.1f  %2.0f %2.0f | %5.2f %5.2f %+5.2f'%(b,i['dinero']/len(dias)/1e6,j['dinero']/len(dias)/1e6,100*j['dinero']/i['dinero'],100*j['viva'],i['hueco'],j['hueco'],o['u'],o['c'],o['ah'],o['t'],100*o['cru'],100*o['crc'],x['u'],x['c'],x['ah']))
    for nm in ('cruzar','osc1800','pegada1800'):
        V=[R[(nm,b)] for b in B if (nm,b) in R]; ds=sorted({d for v in V for d in v['dia']}); m=np.array([np.mean([v['dia'][d] for v in V if d in v['dia']]) for d in ds])
        print('%-11s contratos %d | coste medio USDT %.2f, USDC %.2f | ahorro ya descontado el sesgo %+.2f ± %.2f, t %.1f, días a favor %d de %d | contratos con t>2: %d | de ellos el libro en USDC es %+.2f pb peor antes de comisión'%(nm,len(V),np.mean([v['u'] for v in V]),np.mean([v['c'] for v in V]),m.mean(),m.std(ddof=1)/len(m)**.5,m.mean()/(m.std(ddof=1)/len(m)**.5),(m>0).sum(),len(m),sum(v['ah']>0 and v['t']>2 for v in V),np.mean([v['libro'] for v in V])))
