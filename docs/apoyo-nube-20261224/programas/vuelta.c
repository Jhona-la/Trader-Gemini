// Operación completa con órdenes que esperan. Reglas: PREREGISTRO_VUELTA.md.
// vuelta USDT.csv USDC.csv t0_ms dias SALIDA [segundos de demora de más] [bookTicker USDC: añade q=2, el mismo contrato con su libro de verdad]
#include "base.h"
enum{NV=16}; typedef struct{int sig;double u;int H;}Var;      // H=0: hasta que la señal cambia de signo
static void rebote(Cin*c,float*R){ double*l=malloc(S*8),a=0; for(long s=0;s<S;s++){l[s]=log(c->m[s]);R[s]=NAN;}
  for(long s=1;s<S;s++){ double d=l[s]-l[s-1]; if(!isfinite(d))d=0; a+=d*d; if(s>600){double z=l[s-600]-l[s-601]; if(!isfinite(z))z=0; a-=z*z;} if(s>=601&&a>0){ double r=l[s]-l[s-300]; R[s]=isfinite(r)?-r/(sqrt(a/600)*sqrt(300)):NAN; } } free(l); }
static int llena(Cin*c,long k,int l,double p){ double e=c->tick*.25; return l>0?(c->mnv[k]<p-e||c->mnc[k]<=p+e):(c->mxc[k]>p+e||c->mxv[k]>=p-e); }
int main(int ac,char**av){ T0=atoll(av[3]); DIAS=atoi(av[4]); S=(long)DIAS*86400; int dem=ac>6?atoi(av[6]):0; FILE*F=fopen(av[5],"w");
  long n; double v; Op*o=lee(av[1],&n,&v); if(n<1000) return 2; Cin C[3]; int NQ=ac>7?3:2; C[0]=hace(o,n,v,NULL); free(o); o=lee(av[2],&n,&v); if(n<1000) return 3; C[1]=hace(o,n,v,&C[0]); free(o); if(NQ==3) C[2]=libro(av[7],&C[1]);
  float*G[2]={malloc(S*4),malloc(S*4)}; osc(&C[0],G[0]); rebote(&C[0],G[1]);
  Var V[NV]; int nv=0; int HH[4]={300,900,3600,0}; double UU[2][2]={{.5,.8},{1.5,2.5}}; for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int h=0;h<4;h++)V[nv++]=(Var){a,UU[a][b],HH[h]};
  double TA[3]={5,4,4},MA[3]={2,0,0};
  for(int q=0;q<NQ;q++) for(int i=0;i<NV;i++){ Cin*c=&C[q]; float*g=G[V[i].sig]; double u=V[i].u; int H=V[i].H;
    double*sn=calloc(DIAS,8),*s2=calloc(DIAS,8),*hm=calloc(DIAS,8); long*m=calloc(DIAS,8),*cr=calloc(DIAS,8),*gan=calloc(DIAS,8); int e=0,l=0; double p=NAN,pin=0; long t1=0,tin=0,vale=0;
    for(long s=3600;s<S-2;s++){ double x=isfinite(g[s])?g[s]:0;
      if(e==1){ if(s>vale&&llena(c,s,l,p)){ pin=p; tin=s; e=2; } else if(l*x<u/2||s-t1>=300){ e=0; } else { double np=l>0?c->b[s]:c->a[s]; if(np!=p){p=np; vale=s+dem;} } }
      else if(e==3){ int fin=0; double pf=0,co=0; if(s>vale&&llena(c,s,-l,p)){ fin=1; pf=p; co=2*MA[q]; } else if(s-t1>=600){ fin=2; pf=l>0?c->b[s+1]:c->a[s+1]; co=MA[q]+TA[q]; } else { double np=l>0?c->a[s]:c->b[s]; if(np!=p){p=np; vale=s+dem;} }
        if(fin){ double r=l*(pf-pin)/pin*1e4-co; long d=tin/86400; if(isfinite(r)){ sn[d]+=r;s2[d]+=r*r;m[d]++;cr[d]+=fin==2;gan[d]+=r>0;hm[d]+=s-tin; } e=0; } }
      if(e==2&&((H&&s-tin>=H)||(!H&&(l*x<=0||s-tin>=3600)))){ e=3; t1=s; p=l>0?c->a[s]:c->b[s]; vale=s+dem; }
      else if(e==0&&s>=3600&&s<S-5000){ l=x>=u?1:x<=-u?-1:0; if(l&&isfinite(c->b[s])){ e=1; t1=s; p=l>0?c->b[s]:c->a[s]; vale=s+dem; } } }
    for(int d=0;d<DIAS;d++) fprintf(F,"%d,%c,%.1f,%d,%d,%ld,%.4f,%.4f,%ld,%ld,%.0f\n",q,"OR"[V[i].sig],u,H,d,m[d],sn[d],s2[d],cr[d],gan[d],hm[d]);
    free(sn);free(s2);free(hm);free(m);free(cr);free(gan); }
  fclose(F); return 0; }
