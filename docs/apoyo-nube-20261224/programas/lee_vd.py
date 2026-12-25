# Lee la prueba de ida y vuelta. lee_vd.py DIR DEMORA MES...   Regla: PREREGISTRO_VUELTA.md
import sys, numpy as np
from calendar import monthrange
DIR,DEM=sys.argv[1],sys.argv[2]; MESES=sys.argv[3:]; MON=['BTC','ETH','SOL','ZEC','XRP','BNB','DOGE','NEAR','1000PEPE']
def dias(m): a,b=map(int,m[:7].split('-')); return int(m.split(':')[1]) if ':' in m else monthrange(a,b)[1]
off={}; T=0
for m in MESES: off[m]=T; T+=dias(m)
S={}   # (q,sig,u,H) -> arrays [9][T] de n, suma, cruces, ganadoras, segundos
for i,b in enumerate(MON):
    for m in MESES:
        for l in open(f'{DIR}/{b}-{m[:7]}-{DEM}.csv'):
            q,g,u,H,d,n,s,s2,cr,gan,hm=l.strip().split(','); k=(int(q),g,u,int(H))
            if k not in S: S[k]=np.zeros((5,9,T))
            S[k][:,i,off[m]+int(d)]=(int(n),float(s),int(cr),int(gan),float(hm))
def t(x): return x.mean()/(x.std(ddof=1)/len(x)**.5)
def fila(k,resta=0):
    n,s,cr,gan,hm=S[k]; dia=(s-resta*n).mean(0); por=(s-resta*n).sum(1)/n.sum(1); return dia,por,n.sum(),cr.sum()/n.sum(),gan.sum()/n.sum(),hm.sum()/n.sum()/60
if __name__=='__main__':
    print(f'{T} días. Resultado neto en pb por operación; bruto = sin comisión')
    print('contrato señal listón salida | operaciones/día  aciertos  min dentro  cruza salida | bruto  neto   t   monedas>0 | neto-1pb   t')
    for q in (1,0):
        for k in sorted(k for k in S if k[0]==q):
            dia,por,n,cr,g,mi=fila(k); com=(0 if q else 4)*1.0+(4 if q else 3)*cr; d1,_,_,_,_,_=fila(k,1)
            print('%s   %s  %s  %5s | %6.1f  %4.1f%%  %5.1f  %4.1f%% | %+5.2f %+5.2f %+6.2f   %d | %+5.2f %+6.2f'%('USDC' if q else 'USDT',k[1],k[2],k[3] or 'signo',n/T,100*g,mi,100*cr,S[k][1].sum()/n+com,S[k][1].sum()/n,t(dia),(por>0).sum(),S[k][1].sum()/n-1,t(d1)))
