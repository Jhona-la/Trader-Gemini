# Entrena los seis modelos de un trimestre con la misma receta de juzga.py y los deja listos para Rust. seis_exporta.py MATRICES DESDE(primer dia del trimestre) SALIDA
import sys,struct,json,numpy as np
D_,INI_,SAL=sys.argv[1:4]; G={}; src=open('juzga.py').read()
def guarda(hz,mod,m): G[hz,mod]=m
j=src.split("; np.savez(f'{D}/juzga_")[0].replace("a,b=src.split(","src=src.replace('g_.fit(A,b);','g_.fit(A,b); guarda(hz,mod,g_);').replace(\"w=pesos(P,hz); W=W+w/6;\",\"PP[hz,mod]=P.copy(); w=pesos(P,hz); W=W+w/6;\"); assert 'guarda(' in src and 'PP[' in src\na,b=src.split(")
assert 'guarda' in j; PP={}; sys.argv=['x',D_,INI_,'seis','100']; exec(j)
assert pd.Timestamp(INI_).is_quarter_start and fe[ini]==pd.Timestamp(INI_) and len(set(tri[ini:]))==1,'un solo trimestre, desde su primer dia: si no, quedaria el modelo del ultimo'
def corte32(t): z=np.float32(t); return np.nextafter(z,np.float32(-np.inf)) if float(z)>t else z # el f32 mayor que no pasa del corte
import os; os.makedirs(SAL,exist_ok=True)
with open(SAL+'/cartera_seis.bin','wb') as f: # SEIS1, monedas da igual: por modelo, 47 f64 (lineal) o arboles
    f.write(b'SEIS1\0\0\0'); f.write(struct.pack('<II',X.shape[-1],100))
    for hz in(12,24,72):
        l=G[hz,'lineal']; f.write(struct.pack('<I',hz)); f.write(np.concatenate([l.coef_,[l.intercept_]]).astype('<f8').tobytes())
        t=G[hz,'arboles']; ps=[p[0].nodes for p in t._predictors]; f.write(struct.pack('<dI',float(np.ravel(t._baseline_prediction)[0]),len(ps)))
        for no in ps:
            f.write(struct.pack('<I',len(no)))
            for o in no: f.write(struct.pack('<Bxxxff',255 if o['is_leaf'] else o['feature_idx'],corte32(o['num_threshold']),np.float32(o['value']))+struct.pack('<HH',o['left'],o['right']))
te=slice(ini,None); np.savez(SAL+'/refe.npz',hs=hs[te],X=X[:,te][:,60::97],cuales=np.arange(len(hs))[te][60::97],V=V[:,te],vivo=vivo[:,te],W=W[:,te],seis=C['seis'][:,te],**{'P%d%s'%k:v[:,te] for k,v in PP.items()})
json.dump(dict(L=L,H0=int(H0),nom=nom),open(SAL+'/refe.json','w')); print('LISTO',os.path.getsize(SAL+'/cartera_seis.bin'))
