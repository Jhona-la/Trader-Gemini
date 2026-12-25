import json,urllib.request,zipfile,io,concurrent.futures as cf,os,hashlib,sys
M=json.load(open('meses.json')); B='https://data.binance.vision/data/futures/um/monthly'; os.makedirs('d',exist_ok=True)
T=[]
for s in [x for x in M if x.endswith('USDC')]:
    for q in (s,s[:-1]+'T'):
        for m in M[s]:
            T+= [(f'{B}/fundingRate/{q}/{q}-fundingRate-{m}.zip',f'd/{q}-f-{m}.csv'),(f'{B}/klines/{q}/1h/{q}-1h-{m}.zip',f'd/{q}-k-{m}.csv')]
def una(t):
    u,o=t
    if os.path.exists(o): return None
    for i in range(3):
        try:
            z=urllib.request.urlopen(u,timeout=60).read(); h=urllib.request.urlopen(u+'.CHECKSUM',timeout=60).read().decode().split()[0]
            if hashlib.sha256(z).hexdigest()!=h: continue
            f=zipfile.ZipFile(io.BytesIO(z)); open(o,'wb').write(f.read(f.namelist()[0])); return None
        except Exception as e: r=str(e)[:60]
    return u.split('monthly/')[1]+' '+r
with cf.ThreadPoolExecutor(24) as ex: mal=[x for x in ex.map(una,T) if x]
print('archivos',len(T),'fallos',len(mal)); print('\n'.join(mal[:12]))
