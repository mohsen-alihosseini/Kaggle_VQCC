// Generic flip-graph rank search for a tensor over GF(2), factor dims <= 64.
// Tensor file: "na nb nc K" then K lines "i j k" (entries equal to 1).
// usage: flipg tensor.txt seed target maxsec walklen pluses
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#define MAXR 400
#define POOL 256
typedef uint64_t vec;
typedef struct { int R; vec f[3][MAXR]; } Scheme;
static int dim[3]; static vec Tm[64][64]; // Tm[i][j] = c-vector
static uint64_t rs;
static inline uint64_t rnd(void){ rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static int verify(Scheme *s){
    for(int i=0;i<dim[0];i++) for(int j=0;j<dim[1];j++){
        vec x=0; for(int r=0;r<s->R;r++) if((s->f[0][r]>>i&1)&&(s->f[1][r]>>j&1)) x^=s->f[2][r];
        if(x!=Tm[i][j]) return 0; }
    return 1;
}
static void del(Scheme *s,int k){ s->R--; for(int t=0;t<3;t++) s->f[t][k]=s->f[t][s->R]; }
static int reduce_group(Scheme *s,int t,vec v){
    int u=(t+1)%3, w=(t+2)%3; int idx[MAXR],m=0;
    for(int k=0;k<s->R;k++) if(s->f[t][k]==v) idx[m++]=k;
    if(m<2) return 0;
    int du=dim[u]; vec M[64]; memset(M,0,sizeof M);
    for(int q=0;q<m;q++){ int k=idx[q]; vec U=s->f[u][k]; while(U){ int p=__builtin_ctzll(U); U&=U-1; M[p]^=s->f[w][k]; } }
    vec basis[64], red[64], redc[64]; int piv[64], nb=0; vec coef[64];
    for(int p=0;p<du;p++){
        vec x=M[p], cm=0;
        for(int l=0;l<nb;l++) if(x>>piv[l]&1){ x^=red[l]; cm^=redc[l]; }
        if(x){ basis[nb]=M[p]; red[nb]=x; redc[nb]=cm^(1ULL<<nb); piv[nb]=63-__builtin_clzll(x); coef[p]=1ULL<<nb; nb++; if(nb>=m) return 0; }
        else coef[p]=cm;
    }
    if(nb>=m) return 0;
    for(int q=m-1;q>=0;q--) del(s,idx[q]);
    for(int l=0;l<nb;l++){ vec uu=0; for(int p=0;p<du;p++) if(coef[p]>>l&1) uu|=1ULL<<p;
        if(!uu||!basis[l]) continue; int R=s->R; s->f[t][R]=v; s->f[u][R]=uu; s->f[w][R]=basis[l]; s->R++; }
    return 1;
}
static void reduce_all(Scheme *s){
    int ch=1;
    while(ch){ ch=0;
        for(int k=0;k<s->R;k++) if(!s->f[0][k]||!s->f[1][k]||!s->f[2][k]){ del(s,k); k--; ch=1; }
        for(int t=0;t<3&&!ch;t++) for(int k=0;k<s->R&&!ch;k++){ int dup=0; for(int j=0;j<k;j++) if(s->f[t][j]==s->f[t][k]){dup=1;break;}
            if(!dup && reduce_group(s,t,s->f[t][k])) ch=1; }
    }
}
static void plus(Scheme *s){
    int p=rnd()%s->R, q=rnd()%s->R; if(p==q) q=(p+1)%s->R; int t=rnd()%3, u=(t+1)%3, w=(t+2)%3, R=s->R;
    vec a=s->f[t][p],b=s->f[u][p],c=s->f[w][p],a2=s->f[t][q],b2=s->f[u][q],c2=s->f[w][q];
    s->f[t][p]=a^a2;
    s->f[t][q]=a2; s->f[u][q]=b^b2; s->f[w][q]=c;
    s->f[t][R]=a2; s->f[u][R]=b2; s->f[w][R]=c^c2; s->R++;
}
static int flip(Scheme *s){
    int idx[MAXR];
    for(int tries=0;tries<64;tries++){
        int i=rnd()%s->R, t=rnd()%3, m=0;
        for(int k=0;k<s->R;k++) if(k!=i && s->f[t][k]==s->f[t][i]) idx[m++]=k;
        if(!m) continue;
        int j=idx[rnd()%m]; int u=(t+1+(rnd()&1))%3, w=3-t-u;
        s->f[u][i]^=s->f[u][j]; s->f[w][j]^=s->f[w][i]; return 1;
    }
    return 0;
}
static Scheme pool[POOL]; static int npool=0, prank=1<<30;
static void pool_add(Scheme *s){ if(s->R<prank){prank=s->R;npool=0;} if(s->R>prank) return; if(npool<POOL) pool[npool++]=*s; else pool[rnd()%POOL]=*s; }
int main(int argc,char**argv){
    FILE *f=fopen(argv[1],"r"); int K; if(fscanf(f,"%d %d %d %d",&dim[0],&dim[1],&dim[2],&K)!=4) return 1;
    static Scheme s; s.R=0;
    for(int e=0;e<K;e++){ int i,j,k; if(fscanf(f,"%d %d %d",&i,&j,&k)!=3) return 1; Tm[i][j]^=1ULL<<k; }
    fclose(f);
    uint64_t seed=strtoull(argv[2],0,10); int target=atoi(argv[3]); int maxsec=atoi(argv[4]); long walklen=atol(argv[5]); int pluses=atoi(argv[6]);
    rs=seed*0x9E3779B97F4A7C15ULL+12345; for(int i=0;i<10;i++) rnd();
    for(int i=0;i<dim[0];i++) for(int j=0;j<dim[1];j++) if(Tm[i][j]){ s.f[0][s.R]=1ULL<<i; s.f[1][s.R]=1ULL<<j; s.f[2][s.R]=Tm[i][j]; s.R++; }
    if(argc>7){ FILE*g=fopen(argv[7],"r"); if(fscanf(g,"%d",&s.R)!=1) return 1; for(int r=0;r<s.R;r++){ unsigned long long a,b,c; if(fscanf(g,"%llu %llu %llu",&a,&b,&c)!=3) return 1; s.f[0][r]=a;s.f[1][r]=b;s.f[2][r]=c; } fclose(g); }
    if(!verify(&s)){ fprintf(stderr,"bad start\n"); return 1; }
    reduce_all(&s); pool_add(&s);
    time_t t0=time(0); long long walks=0,steps=0; int best=s.R;
    printf("start rank %d\n",s.R); fflush(stdout);
    while(time(0)-t0<maxsec){
        s=pool[rnd()%npool]; walks++;
        int np=pluses>0?(int)(rnd()%(pluses+1)):0; for(int q=0;q<np;q++) plus(&s);
        reduce_all(&s);
        for(long w=0;w<walklen;w++){
            if(!flip(&s)){ plus(&s); continue; } steps++;
            int before=s.R; reduce_all(&s);
            if(s.R<before && s.R<=prank){
                if(!verify(&s)){ fprintf(stderr,"VERIFY FAIL\n"); return 2; }
                if(s.R<best){ best=s.R; char fn[200]; sprintf(fn,"%s.r%d.s%llu",argv[1],s.R,(unsigned long long)seed);
                    FILE*o=fopen(fn,"w"); fprintf(o,"%d\n",s.R); for(int r=0;r<s.R;r++) fprintf(o,"%llu %llu %llu\n",(unsigned long long)s.f[0][r],(unsigned long long)s.f[1][r],(unsigned long long)s.f[2][r]); fclose(o);
                    printf("walk %lld step %lld rank %d (%lds)\n",walks,steps,s.R,(long)(time(0)-t0)); fflush(stdout);
                    if(s.R<=target) return 0; }
                pool_add(&s);
            }
            if(s.R==prank && (rnd()&1023)==0) pool_add(&s);
        }
    }
    printf("done best %d walks %lld steps %lld\n",best,walks,steps);
    return 0;
}
