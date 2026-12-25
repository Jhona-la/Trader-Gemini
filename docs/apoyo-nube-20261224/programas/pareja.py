# Pareja USDT/USDC de la misma moneda. pareja.py DESDE HASTA(sin incluir) [k u]   Reglas: PREREGISTRO_PAREJA.md
import sys,json,os,numpy as np,pandas as pd
A,Z=pd.Timestamp(sys.argv[1]),pd.Timestamp(sys.argv[2]); UNA=sys.argv[3:5]
M=json.load(open('meses.json')); H=3600_000; T8=8*H
# 60 días antes de DESDE para calentar la media; nunca se lee nada después de HASTA
mes=[str(p) for p in pd.period_range(A-pd.Timedelta(days=60),Z-pd.Timedelta(days=1),freq='M')]
t0=int((A-pd.Timedelta(days=60)).value//10**6)//T8*T8; t1=int(Z.value//10**6); n=(t1-t0)//T8
def lee(s,tipo):
    f=[f'd/{s}-{tipo}-{m}.csv' for m in mes]; f=[x for x in f if os.path.exists(x)]
    if not f: return None
    return np.concatenate([np.atleast_2d(np.genfromtxt(x,delimiter=',',skip_header=1 if open(x).read(1).isalpha() else 0)) for x in f])
def funding(s,tarde=0):   # tarde=1: lo que se cobra ya dentro, (t0+(i-1)*8h+1h, t0+i*8h+1h]
    a=lee(s,'f'); y=np.full(n+1,np.nan)
    if a is None: return y
    h=np.round(a[:,0]/H)*H; i=(np.ceil((h-t0-tarde*H)/T8)).astype(int); ok=(i>=0)&(i<=n)      # el tramo i cobra lo de (t0+(i-1)*8h, t0+i*8h]
    y[np.unique(i[ok])]=0; np.add.at(y,i[ok],a[ok,2]*1e4); return y
def precio(s):   # cierre de la hora que empieza en t0+i*8h: el precio al que ya se ha cumplido
    a=lee(s,'k'); y=np.full(n+1,np.nan)
    if a is None: return y
    t=a[:,0]; i=((t-t0)/T8); e=np.round(i).astype(int); ok=(np.abs(i-e)<1e-9)&(e>=0)&(e<=n); y[e[ok]]=a[ok,4]; return y
L=[s[:-1] for s in M if s.endswith('USDC')]; L=[x for x in L if os.path.exists(f'd/{x}T-f-{mes[-1]}.csv') or any(os.path.exists(f'd/{x}C-f-{m}.csv') for m in mes)]
FT=np.array([funding(x+'T') for x in L]); FC=np.array([funding(x+'C') for x in L]); PT=np.array([precio(x+'T') for x in L]); PC=np.array([precio(x+'C') for x in L])
D=FT-FC; DC=np.array([funding(x+'T',1)-funding(x+'C',1) for x in L]); base=np.log(PC/PT)*1e4
ini=int((int(A.value//10**6)-t0)//T8)
CM={l.split()[0]:float(l.split()[1])+float(l.split()[2])+.5 for l in open('costes_dic.txt')}; PROPIO=np.array([CM.get(x[:-3],10.7) for x in L])
def corre(k,u,abre=6.3,PMAX=10):
    m=pd.DataFrame(D.T).rolling(k,min_periods=k).mean().values.T   # con lo cobrado hasta t0+i*8h
    w=np.zeros(len(L)); R=np.zeros(n); piezas=np.zeros((4,n)); ops=0; W=np.zeros((len(L),n)); peor=0; ent=np.zeros(len(L))
    for i in range(ini,n):
        s=m[:,i]; vivo=np.isfinite(PT[:,i])&np.isfinite(PC[:,i])&np.isfinite(s); nuevo=w.copy()
        for c in np.flatnonzero(w): 
            if not vivo[c] or abs(s[c])<u/4 or np.sign(s[c])!=w[c]: nuevo[c]=0
        libres=PMAX-int((nuevo!=0).sum()); cand=[c for c in np.argsort(-np.abs(np.where(vivo,s,0))) if vivo[c] and nuevo[c]==0 and w[c]==0 and abs(s[c])>=u][:max(0,libres)]
        for c in cand: nuevo[c]=np.sign(s[c]); ent[c]=base[c,i]
        faltan=globals().setdefault('FALTAN',[0]); faltan[0]+=int(((nuevo!=0)&~np.isfinite(base[:,i+1])).sum()); cam=np.abs(nuevo-w); ops+=int((cam>0).sum()); w=nuevo; W[:,i]=w
        # w=+1: comprado USDC, vendido USDT
        db=np.nan_to_num(base[:,i+1]-base[:,i]); df=np.nan_to_num(DC[:,i+1])
        piezas[0,i]=(w*df).sum()/PMAX; piezas[1,i]=(w*db).sum()/PMAX; piezas[2,i]=(cam*(PROPIO if abre is None else abre)).sum()/PMAX; piezas[3,i]=(w!=0).sum()
        peor=min(peor,np.min(np.where(w!=0,w*(np.where(np.isfinite(base[:,i+1]),base[:,i+1],base[:,i])-ent),0)))
    R=piezas[0]+piezas[1]-piezas[2]; return R[ini:],piezas[:,ini:],ops,W,peor
def dia(r): x=r[:len(r)//3*3].reshape(-1,3).sum(1); return x
def t(x): return x.mean()/(x.std(ddof=1)/len(x)**.5)
if __name__=='__main__':
    dias=(Z-A).days; fe=pd.date_range(A,periods=dias); print(f'{len(L)} monedas, {dias} días, de {A.date()} a {Z.date()}; diferencia media absoluta de financiación por tramo: {np.nanmean(np.abs(D[:,ini:])):.2f} pb')
    for k in ([int(UNA[0])] if UNA else (3,9,21)):
        for u in ([float(UNA[1])] if UNA else (.5,1.,2.)):
            r,p,o,W,peor=corre(k,u); d=dia(r); s=pd.Series(d,index=fe[:len(d)]); sem=s.groupby([s.index.year,(s.index.month-1)//6+1]).sum(); an=365/dias/100
            rc,_,_,_,_=corre(k,u,13.0); rp,_,_,_,_=corre(k,u,None); acu=np.cumsum(d); caida=(acu-np.maximum.accumulate(np.r_[0,acu])[1:]).min()/100
            print(f'k={k:2d} u={u:.1f} | parejas {p[3].mean():4.1f} aperturas+cierres {o:5d} | %/año: financiación {p[0].sum()*an:+6.2f} precio {p[1].sum()*an:+6.2f} coste {-p[2].sum()*an:+6.2f} = NETO {d.sum()*an:+6.2f} t {t(d):+5.2f} | semestres {" ".join("%+.1f"%(x/100) for x in sem)} | peor caída {caida:.1f} % | cruzando {dia(rc).sum()*an:+.2f} (t {t(dia(rc)):+.1f}) | con el coste de cada moneda {dia(rp).sum()*an:+.2f} (t {t(dia(rp)):+.1f}) | por dinero usado {d.sum()*an/max(p[3].mean()/10,1e-9):+.1f} % | peor separación {peor:.0f} pb')
    print('tramos con pareja abierta y sin precio al final:',globals().get('FALTAN'))
