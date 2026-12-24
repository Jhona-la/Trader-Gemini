# Pasa los .zip de una hora a matrices f4 en disco. todas_lee.py SALIDA HASTA(AAAA-MM, excluido) DIR...
import numpy as np,pandas as pd,glob,os,sys,zipfile,io
from multiprocessing import Pool
S,HA=sys.argv[1:3]; DD=sys.argv[3:]; os.makedirs(S,exist_ok=True); H0=int(pd.Timestamp('2021-01-01').timestamp())//3600; n=int(pd.Timestamp(HA+'-01').timestamp())//3600-H0
FU={'USDCUSDT','BTCDOMUSDT','DEFIUSDT','FOOTBALLUSDT','BLUEBIRDUSDT'}
L=sorted({os.path.basename(p).split('-')[0] for d in DD for p in glob.glob(d+'/klines/*.zip') if p[-11:-4]<HA}-FU); json=__import__('json')
def lee(p):
    z=zipfile.ZipFile(p); b=z.read(z.namelist()[0]); return pd.read_csv(io.BytesIO(b),header=None if b[:1].isdigit() else 0).to_numpy()
def fich(c,m): 
    r={}
    for d in DD:
        for p in glob.glob(f'{d}/{c}/{m}-*.zip'):
            if p[-11:-4]<HA: r[p[-11:-4]]=p
    return [r[k] for k in sorted(r)]
def una(m):
    Q=np.full((7,n),np.nan,'f4'); pr=np.full(n,np.nan,'f4'); fu=np.zeros(n,'f4'); fl=np.full(n,np.nan,'f4'); mal=0
    def pon(d): k=(d[:,0].astype(float)//3600000).astype('int64')-H0; q=(k>=0)&(k<n); return k[q],q
    for p in fich('klines',m):
        try: d=lee(p); k,q=pon(d); Q[:,k]=np.stack([d[:,j] for j in(4,2,3,5,7,8,10)]).astype(float)[:,q]
        except Exception: mal+=1
    for p in fich('premiumIndexKlines',m):
        try: d=lee(p); k,q=pon(d); pr[k]=d[:,4].astype(float)[q]
        except Exception: mal+=1
    for p in fich('fundingRate',m):
        try: d=lee(p); k,q=pon(d); np.add.at(fu,k,d[:,-1].astype(float)[q].astype('f4')); fl[k]=d[:,-1].astype(float)[q]
        except Exception: mal+=1
    return Q,pr,fu,fl,mal
if __name__=='__main__':
    K=['c','hi','lo','v','qv','nt','tb','pr','fu','fl']; M={k:np.lib.format.open_memmap(f'{S}/{k}.npy','w+','<f4',(len(L),n)) for k in K}; mal=0
    with Pool(2) as p:
        for i,(Q,pr,fu,fl,x) in enumerate(p.imap(una,L,chunksize=4)):
            for j in range(7): M[K[j]][i]=Q[j]
            M['pr'][i]=pr; M['fu'][i]=fu; M['fl'][i]=fl; mal+=x
    json.dump(dict(L=L,n=n,H0=H0,hasta=HA),open(S+'/m.json','w')); print('monedas',len(L),'horas',n,'archivos malos',mal)
