// Lo que acierta la señal sola: entra y sale al precio medio, sin órdenes ni comisión. Mismas señales y salidas que vuelta.c.
// medio USDT.csv t0_ms dias SALIDA
#include "base.h"
enum{NV=16}; typedef struct{int sig;double u;int H;}Var;
static void rebote(Cin*c,float*R){ double*l=malloc(S*8),a=0; for(long s=0;s<S;s++){l[s]=log(c->m[s]);R[s]=NAN;}
  for(long s=1;s<S;s++){ double d=l[s]-l[s-1]; if(!isfinite(d))d=0; a+=d*d; if(s>600){double z=l[s-600]-l[s-601]; if(!isfinite(z))z=0; a-=z*z;} if(s>=601&&a>0){ double r=l[s]-l[s-300]; R[s]=isfinite(r)?-r/(sqrt(a/600)*sqrt(300)):NAN; } } free(l); }
int main(int ac,char**av){ T0=atoll(av[2]); DIAS=atoi(av[3]); S=(long)DIAS*86400; FILE*F=fopen(av[4],"w");
  long n; double v; Op*o=lee(av[1],&n,&v); if(n<1000) return 2; Cin C=hace(o,n,v,NULL); free(o);
  float*G[2]={malloc(S*4),malloc(S*4)}; osc(&C,G[0]); rebote(&C,G[1]);
  Var V[NV]; int nv=0; int HH[4]={300,900,3600,0}; double UU[2][2]={{.5,.8},{1.5,2.5}}; for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int h=0;h<4;h++)V[nv++]=(Var){a,UU[a][b],HH[h]};
  for(int i=0;i<NV;i++){ float*g=G[V[i].sig]; double u=V[i].u; int H=V[i].H; double*sn=calloc(DIAS,8),*s2=calloc(DIAS,8),*hm=calloc(DIAS,8); long*m=calloc(DIAS,8),*gan=calloc(DIAS,8); int e=0,l=0; double pin=0; long tin=0;
    for(long s=3600;s<S-2;s++){ double x=isfinite(g[s])?g[s]:0;
      if(e&&s>tin&&((H&&s-tin>=H)||(!H&&(l*x<=0||s-tin>=3600)))){ double r=l*(C.m[s+1]-pin)/pin*1e4; long d=tin/86400; if(isfinite(r)){sn[d]+=r;s2[d]+=r*r;m[d]++;gan[d]+=r>0;hm[d]+=s-tin;} e=0; }
      else if(!e&&s<S-5000){ l=x>=u?1:x<=-u?-1:0; if(l&&isfinite(C.m[s+1])){ e=1; pin=C.m[s+1]; tin=s+1; } } }
    for(int d=0;d<DIAS;d++) fprintf(F,"1,%c,%.1f,%d,%d,%ld,%.4f,%.4f,0,%ld,%.0f\n","OR"[V[i].sig],u,H,d,m[d],sn[d],s2[d],gan[d],hm[d]);
    free(sn);free(s2);free(hm);free(m);free(gan); }
  fclose(F); return 0; }
