import glob,collections,sys
import numpy as np
M="BTC ETH SOL BNB XRP DOGE ADA AVAX LINK LTC ZEC GALA FIL AAVE ZIL ALGO EGLD UNI ETC DOT NEAR BCH XLM AXS ATOM TRX BAT DASH XMR COMP THETA VET SNX RUNE SAND MANA ENJ ICP".split()
def carga(dirr):
    D={};I={}
    for f in sorted(glob.glob(dirr+'/*.csv')):
        s=f.split('/')[-1][:-4]
        for l in open(f):
            c=l.strip().split(',')
            if c[0]=='M': I[(s,int(c[1]))]=dict(tick=float(c[2]),dinero=float(c[3]),ops=float(c[4]),viva=float(c[5]),hueco=float(c[6]))
            else:
                n=int(c[5]); 
                if n: D[(s,int(c[1]),int(c[2]),int(c[3]),c[4])]=(n,float(c[6]),float(c[7]),int(c[8]),float(c[9]),float(c[10]))
    return D,I
if __name__=='__main__':
    D,I=carga('sal_nov'); hay=[m for m in M if (m,0) in I]; print('CONTROL A. monedas del Consejo con datos:',len(hay),'| faltan',[m for m in M if m not in hay])
    TA,MA=5.0,2.0
    for r in (1,0):
        print('regla',['operaciones','libro (la del Consejo)'][r])
        for nm,ref in (('cruzar',6.8),('pegada1800',4.6),('osc1800',3.66)):
            dias=[]
            for d in range(17,30):       # 18 al 30 de noviembre, cuando existe la captura del Consejo
                s=n=0
                for m in hay:
                    k=(m,0,d,0 if nm=='cruzar' else r,nm)
                    if k in D: v=D[k]; s+=v[1]+TA*v[3]+MA*(v[0]-v[3]); n+=v[0]
                dias.append(s/n)
            print('  %-12s %5.2f pb por lado (entre dias ±%.2f) | Consejo %.2f | dif %+.2f'%(nm,np.mean(dias),np.std(dias,ddof=1)/len(dias)**.5,ref,np.mean(dias)-ref))
