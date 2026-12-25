// Coste de cumplir una orden pequeña, medido con operaciones públicas. Ver PREREGISTRO_USDC.md.
// cinta USDT.csv USDC.csv t0_ms dias SALIDA     (los csv pueden ser tuberías; USDC.csv puede ser "-" para medir sólo USDT)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
typedef struct{double p; float q; uint32_t t; } Op;      // t = ms desde t0 (caben 49 dias); signo de q: + compra agresiva, - venta agresiva
typedef struct{ double *b,*a,*m; float *mnv,*mxv,*mnc,*mxc; float *hueco; double vol,nops; double tick; long viva; } Cin;
static long S; static int64_t T0; static int DIAS;
static double num(char**c){ char*e; double v=strtod(*c,&e); *c=e; return v; }
static Op* lee(const char*f,long*n,double*vol){
  FILE*F=fopen(f,"r"); if(!F){perror(f);exit(1);} static char buf[1<<22]; setvbuf(F,buf,_IOFBF,sizeof buf);
  long cap=1<<22; Op*o=malloc(cap*sizeof(Op)); *n=0; *vol=0; char l[256]; 
  while(fgets(l,sizeof l,F)){ if(l[0]<'0'||l[0]>'9') continue; char*c=l; 
    while(*c&&*c!=',')c++; c++; double p=num(&c); c++; double q=num(&c); c++; while(*c!=',')c++; c++; while(*c!=',')c++; c++;
    int64_t t=0; while(*c>='0'&&*c<='9'){t=t*10+(*c-'0');c++;} c++; if(t>100000000000000LL) t/=1000;
    t-=T0; if(t<0||t>=(int64_t)DIAS*86400000LL) continue;
    if(*n==cap){cap*=2;o=realloc(o,cap*sizeof(Op));} 
    int venta=(*c=='t'||*c=='T'||*c=='1'); o[*n].p=p; o[*n].q=venta?-q:q; o[*n].t=(uint32_t)t;
    (*n)++; *vol+=p*q; }
  fclose(F); return o; }
static Cin libro(const char*f,Cin*c){ // mismas operaciones que c, con el mejor precio de verdad: ultimo de cada segundo
  Cin r=*c; r.b=malloc(S*8);r.a=malloc(S*8);r.m=malloc(S*8); for(long s=0;s<S;s++) r.b[s]=r.a[s]=NAN; FILE*F=fopen(f,"r"); static char buf[1<<22]; setvbuf(F,buf,_IOFBF,sizeof buf); char l[256];
  while(fgets(l,sizeof l,F)){ if(l[0]<'0'||l[0]>'9') continue; char*q=l; while(*q!=',')q++; q++; double b=num(&q); q++; num(&q); q++; double a=num(&q); q++; num(&q); q++; int64_t t=0; while(*q>='0'&&*q<='9'){t=t*10+(*q-'0');q++;} t-=T0; if(t<0||t>=(int64_t)DIAS*86400000LL) continue; long s=t/1000; r.b[s]=b; r.a[s]=a; }
  fclose(F); for(long s=1;s<S;s++) if(isnan(r.b[s])){r.b[s]=r.b[s-1];r.a[s]=r.a[s-1];} for(long s=0;s<S;s++) r.m[s]=(r.a[s]+r.b[s])/2; return r; }
static int cmpf(const void*x,const void*y){float a=*(float*)x,b=*(float*)y; return (a>b)-(a<b);}
static Cin hace(Op*o,long n,double vol,Cin*gem){
  Cin c; memset(&c,0,sizeof c); c.vol=vol; c.nops=n;
  c.b=malloc(S*8);c.a=malloc(S*8);c.m=malloc(S*8); c.mnv=malloc(S*4);c.mxv=malloc(S*4);c.mnc=malloc(S*4);c.mxc=malloc(S*4);
  for(long k=0;k<S;k++){c.b[k]=c.a[k]=c.m[k]=NAN;c.mnv[k]=c.mnc[k]=INFINITY;c.mxv[k]=c.mxc[k]=-INFINITY;}
  // tick: menor diferencia positiva entre precios seguidos
  double tk=INFINITY; for(long i=1;i<n;i++){double d=fabs(o[i].p-o[i-1].p); if(d>1e-12&&d<tk)tk=d;} c.tick=tk;
  // hueco habitual por hora: mediana de compra-venta seguidas en 500 ms
  long H=S/3600; float*h=malloc(H*4); float*tmp=malloc((n+1)*4); long i=0; float ult=0;
  for(long k=0;k<H;k++){ long m=0; int64_t fin=(k+1)*3600000LL; for(;i<n&&(int64_t)o[i].t<fin;i++) if(i&&((o[i].q>0)!=(o[i-1].q>0))&&o[i].t-o[i-1].t<=500){ double d=o[i].q>0?o[i].p-o[i-1].p:o[i-1].p-o[i].p; if(d>tk*.5) tmp[m++]=d; }
    if(m>=5){qsort(tmp,m,4,cmpf); ult=tmp[m/2];} h[k]=ult?ult:tk; if(!ult) ult=0; }
  for(long k=H-2;k>=0;k--) if(h[k]==0) h[k]=h[k+1];
  free(tmp); c.hueco=h;
  double b=NAN,a=NAN,mu=NAN; i=0; long vs=0;
  for(long s=0;s<S;s++){ double g=h[s/3600]; int hubo=0;
    for(;i<n&&(int64_t)o[i].t<(s+1)*1000LL;i++){ double p=o[i].p; hubo=1;
      if(o[i].q<0){ b=p; if(!(a>p)) a=p+g; if(a>p+g) a=p+g; if(p<c.mnv[s])c.mnv[s]=p; if(p>c.mxv[s])c.mxv[s]=p; }
      else { a=p; if(!(b<p)) b=p-g; if(b<p-g) b=p-g; if(p<c.mnc[s])c.mnc[s]=p; if(p>c.mxc[s])c.mxc[s]=p; } }
    vs+=hubo;
    if(gem){ double x=gem->m[s]; if(hubo||isnan(mu)){ mu=x; c.b[s]=b;c.a[s]=a; } else if(isfinite(x)&&isfinite(b)){ double r=x/mu, me=(a+b)/2*r, B=floor((me-g/2)/tk+.5)*tk; c.b[s]=B; c.a[s]=B+g; } else {c.b[s]=b;c.a[s]=a;} }
    else { c.b[s]=b; c.a[s]=a; }
    c.m[s]=(c.b[s]+c.a[s])/2; }
  c.viva=vs; return c; }
static void osc(Cin*c,float*N){ long M=S/60; double e=NAN,v=0; for(long s=0;s<S;s++)N[s]=NAN; int cer=0;
  for(long k=0;k<M;k++){ if(cer>=21) for(long s=k*60;s<k*60+60;s++){ double x=(c->m[s]-e)/(c->m[s]*fmax(v,5e-4)); if(x>3)x=3; if(x<-3)x=-3; double f=-(x+.4*x*x*x)*exp(-.5*x*x); N[s]=f>1?1:f<-1?-1:f; }
    double cl=c->m[k*60+59],mx=-INFINITY,mn=INFINITY; for(long s=k*60;s<k*60+60;s++){ if(c->m[s]>mx)mx=c->m[s]; if(c->m[s]<mn)mn=c->m[s]; } if(!isfinite(cl)) continue;
    double r=fmax(mx-mn,cl*1e-3)/cl; if(isnan(e)){e=cl;v=r;} else {e+=2./22*(cl-e); v=.85*v+.15*r;} cer++; } }
// una orden: devuelve coste en pb sin comisión; *como: 0 esperando, 1 cruzando
static double orden(Cin*c,float*N,long T,int l,int W,double u,int regla,int*como,int*seg){
  double m0=c->m[T+1]; double p=NAN; if(!N) p=l>0?c->b[T+1]:c->a[T+1];
  for(int w=1;w<=W;w++){ long k=T+1+w; 
    if(isfinite(p)){ int ll; double ep=c->tick*.25;
      if(regla==0) ll=l>0? (c->mnv[k]<p-ep||c->mnc[k]<=p+ep) : (c->mxc[k]>p+ep||c->mxv[k]>=p-ep);
      else ll=l>0? c->a[k]<=p+ep : c->b[k]>=p-ep;
      if(ll){*como=0;*seg=w;return l*(p-m0)/m0*1e4;} }
    if(!N) p=l>0?c->b[k]:c->a[k]; else { double n=N[k]; p=(isnan(n)||l*n>-u*(1-(double)w/W))?(l>0?c->b[k]:c->a[k]):NAN; } }
  *como=1;*seg=W; long k=T+2+W; double x=l>0?c->a[k]:c->b[k]; return l*(x-m0)/m0*1e4; }
int main(int ac,char**av){ T0=atoll(av[3]); DIAS=atoi(av[4]); S=(long)DIAS*86400;
  FILE*F=fopen(av[5],"w"); long n; double v; Op*o=lee(av[1],&n,&v); if(n<1000){fprintf(stderr,"pocas ops %ld\n",n);return 2;} Cin U=hace(o,n,v,NULL); free(o); Cin C; int hay=strcmp(av[2],"-")!=0; if(hay){ o=lee(av[2],&n,&v); if(n<1000){fprintf(stderr,"pocas ops usdc %ld\n",n);return 3;} C=hace(o,n,v,&U); free(o);} 
  float*N=malloc(S*4); osc(&U,N); Cin V; int real=ac>6; if(real) V=libro(av[6],&C);
  struct{const char*nm;int W;double u;int o;} P[]={{"cruzar",0,0,0},{"pegada1800",1800,0,0},{"osc1800",1800,.1,1},{"pegada300",300,0,0},{"osc300",300,.1,1}}; int NP=5;
  for(int q=0;q<(real?3:hay?2:1);q++){ Cin*c=q==2?&V:q?&C:&U; double g=0; long H=S/3600; if(q<2) for(long k=0;k<H;k++) g+=c->hueco[k]/c->m[k*3600+1800]*1e4/H; else for(long k=0;k<S;k++) if(isfinite(c->m[k])) g+=(c->a[k]-c->b[k])/c->m[k]*1e4/S;
    fprintf(F,"M,%d,%.6g,%.0f,%.0f,%.4f,%.5f\n",q,c->tick,c->vol,c->nops,(double)c->viva/S,g);
    for(int d=0;d<DIAS;d++) for(int r=0;r<2;r++) for(int k=0;k<NP;k++){ if(!P[k].W&&r) continue; double s=0,s2=0,sp=0; long m=0,cr=0; double sg=0;
      for(long T=(long)d*86400+(d?0:3600);T<(long)(d+1)*86400;T+=300){ if(T+1810>=S) continue; if(!isfinite(c->m[T+1])) continue;
        for(int l=1;l>=-1;l-=2){ int como,seg; double x; if(!P[k].W){ x=l*((l>0?c->a[T+1]:c->b[T+1])-c->m[T+1])/c->m[T+1]*1e4; como=1;seg=0;} else x=orden(c,P[k].o?N:NULL,T,l,P[k].W,P[k].u,r,&como,&seg);
          if(!isfinite(x)) continue; s+=x;s2+=x*x;m++;cr+=como;sg+=seg; if(!como) sp+=x; } }
      fprintf(F,"D,%d,%d,%d,%s,%ld,%.6f,%.6f,%ld,%.6f,%.1f\n",q,d,r,P[k].nm,m,s,s2,cr,sp,sg); } }
  fclose(F); return 0; }
