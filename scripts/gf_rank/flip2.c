// Flip-graph search v2 for GF(2^n) multiplication schemes over GF(2).
// Adds: generalized reduction (terms sharing a factor whose other-two-factor matrix has rank < count),
// pool of best-rank schemes, walks of bounded length from pool members with optional plus transitions.
// usage: flip2 n modulus seed target maxsec walklen pluses [scheme_in]
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#define MAXR 300
#define POOL 256
typedef struct { int R; uint16_t a[MAXR], b[MAXR], c[MAXR]; } Scheme;
static int n; static uint32_t modp;
static uint16_t T[16][16];
static uint64_t rs;
static inline uint64_t rnd(void){ rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static uint16_t mulmod(uint32_t x, uint32_t y){
    uint32_t r=0; for(int i=0;i<n;i++) if(y>>i&1) r^=x<<i;
    for(int k=2*n-2;k>=n;k--) if(r>>k&1) r^=modp<<(k-n);
    return (uint16_t)r;
}
static int verify(Scheme *s){
    for(int i=0;i<n;i++) for(int j=0;j<n;j++){
        uint16_t x=0; for(int r=0;r<s->R;r++) if((s->a[r]>>i&1)&&(s->b[r]>>j&1)) x^=s->c[r];
        if(x!=T[i][j]) return 0;
    }
    return 1;
}
static uint16_t *Fac(Scheme *s,int t){ return t==0?s->a:(t==1?s->b:s->c); }
static void del(Scheme *s,int k){ s->R--; s->a[k]=s->a[s->R]; s->b[k]=s->b[s->R]; s->c[k]=s->c[s->R]; }

// generalized reduction for factor type t, value v. returns 1 if rank decreased.
static int reduce_group(Scheme *s,int t,uint16_t v){
    uint16_t *X=Fac(s,t),*U=Fac(s,(t+1)%3),*V=Fac(s,(t+2)%3);
    int idx[MAXR],m=0;
    for(int k=0;k<s->R;k++) if(X[k]==v) idx[m++]=k;
    if(m<2) return 0;
    uint16_t M[16]; memset(M,0,sizeof M);
    for(int q=0;q<m;q++){ int k=idx[q]; for(int p=0;p<n;p++) if(U[k]>>p&1) M[p]^=V[k]; }
    // row-reduce: basis vectors beta_l, track for each row p its coefficient mask over basis
    uint16_t basis[16], piv[16]; int nb=0; uint16_t coef[16];
    uint16_t red[16]; uint16_t redc[16]; // reduced basis vectors with combination masks over basis indices
    for(int p=0;p<n;p++){
        uint16_t w=M[p], cm=0;
        for(int l=0;l<nb;l++) if(w>>piv[l]&1){ w^=red[l]; cm^=redc[l]; }
        if(w){ int h=31-__builtin_clz(w); basis[nb]=M[p]; red[nb]=w; redc[nb]=cm^(1u<<nb); piv[nb]=h;
               // keep red fully reduced against new pivot not needed for correctness
               coef[p]=(uint16_t)(1u<<nb); nb++; }
        else coef[p]=cm;
    }
    if(nb>=m) return 0;
    // M = sum_l (column of coef bit l) (x) basis[l]
    // remove group terms (descending idx), then add nb new terms
    for(int q=m-1;q>=0;q--) del(s,idx[q]);
    for(int l=0;l<nb;l++){
        uint16_t u=0; for(int p=0;p<n;p++) if(coef[p]>>l&1) u|=1u<<p;
        if(!u||!basis[l]) continue;
        int R=s->R; X[R]=v; U[R]=u; V[R]=basis[l]; s->R++;
    }
    return 1;
}
static void reduce_all(Scheme *s){
    int ch=1;
    while(ch){ ch=0;
        for(int k=0;k<s->R;k++) if(!s->a[k]||!s->b[k]||!s->c[k]){ del(s,k); k--; ch=1; }
        for(int t=0;t<3 && !ch;t++){ uint16_t *X=Fac(s,t);
            for(int k=0;k<s->R && !ch;k++){ int dup=0; for(int j=0;j<k;j++) if(X[j]==X[k]){dup=1;break;}
                if(!dup && reduce_group(s,t,X[k])) ch=1; } }
    }
}
static int reduce_local(Scheme *s,int i,int j){
    // after a flip touching terms i,j: check groups of their factor values
    uint16_t va[2]={s->a[i],s->a[j]}, vb[2]={s->b[i],s->b[j]}, vc[2]={s->c[i],s->c[j]};
    int ch=0;
    if(!s->a[i]||!s->b[i]||!s->c[i]||!s->a[j]||!s->b[j]||!s->c[j]){ reduce_all(s); return 1; }
    for(int q=0;q<2;q++){
        if(reduce_group(s,0,va[q])) { ch=1; break; }
        if(reduce_group(s,1,vb[q])) { ch=1; break; }
        if(reduce_group(s,2,vc[q])) { ch=1; break; }
    }
    if(ch) reduce_all(s);
    return ch;
}
static void plus(Scheme *s){
    int p=rnd()%s->R, q=rnd()%s->R; if(p==q) q=(p+1)%s->R;
    int t=rnd()%3; // rotate roles
    uint16_t *X=Fac(s,t),*Y=Fac(s,(t+1)%3),*Z=Fac(s,(t+2)%3);
    uint16_t a=X[p],b=Y[p],c=Z[p],a2=X[q],b2=Y[q],c2=Z[q]; int R=s->R;
    X[p]=a^a2; Y[p]=b; Z[p]=c;
    X[q]=a2; Y[q]=b^b2; Z[q]=c;
    X[R]=a2; Y[R]=b2; Z[R]=c^c2; s->R++;
}
// one flip: uniform over (i, type, partner)
static int flip(Scheme *s,int *oi,int *oj){
    int idx[MAXR];
    for(int tries=0;tries<64;tries++){
        int i=rnd()%s->R, t=rnd()%3; uint16_t *X=Fac(s,t); int m=0;
        for(int k=0;k<s->R;k++) if(k!=i && X[k]==X[i]) idx[m++]=k;
        if(!m) continue;
        int j=idx[rnd()%m];
        int u=(t+1+(rnd()&1))%3, v=3-t-u; uint16_t *U=Fac(s,u),*V=Fac(s,v);
        U[i]^=U[j]; V[j]^=V[i]; *oi=i; *oj=j; return 1;
    }
    return 0;
}
static void save(Scheme *s,const char *fn){
    FILE *f=fopen(fn,"w"); fprintf(f,"%d %d %u\n",s->R,n,modp);
    for(int r=0;r<s->R;r++) fprintf(f,"%u %u %u\n",s->a[r],s->b[r],s->c[r]); fclose(f);
}
static Scheme pool[POOL]; static int npool=0, prank=1<<30;
static void pool_add(Scheme *s){
    if(s->R<prank){ prank=s->R; npool=0; }
    if(s->R>prank) return;
    if(npool<POOL) pool[npool++]=*s; else pool[rnd()%POOL]=*s;
}
int main(int argc,char**argv){
    n=atoi(argv[1]); modp=(uint32_t)atoi(argv[2]); uint64_t seed=strtoull(argv[3],0,10);
    int target=atoi(argv[4]); int maxsec=atoi(argv[5]); long walklen=atol(argv[6]); int pluses=atoi(argv[7]);
    rs=seed*0x9E3779B97F4A7C15ULL+12345; for(int i=0;i<10;i++) rnd();
    for(int i=0;i<n;i++) for(int j=0;j<n;j++) T[i][j]=mulmod(1u<<i,1u<<j);
    static Scheme s;
    if(argc>8){ FILE*f=fopen(argv[8],"r"); int nn; unsigned mp; if(fscanf(f,"%d %d %u",&s.R,&nn,&mp)!=3) return 1;
        for(int r=0;r<s.R;r++){ unsigned a,b,c; if(fscanf(f,"%u %u %u",&a,&b,&c)!=3) return 1; s.a[r]=a;s.b[r]=b;s.c[r]=c; } fclose(f);
    } else { s.R=0; for(int i=0;i<n;i++) for(int j=0;j<n;j++){ s.a[s.R]=1u<<i; s.b[s.R]=1u<<j; s.c[s.R]=T[i][j]; s.R++; } }
    if(!verify(&s)){ fprintf(stderr,"bad start\n"); return 1; }
    reduce_all(&s); pool_add(&s);
    time_t t0=time(0); long long walks=0, steps=0; int best=s.R;
    printf("start rank %d\n",s.R); fflush(stdout);
    while(time(0)-t0<maxsec){
        s=pool[rnd()%npool]; walks++;
        int np = pluses>0 ? (int)(rnd()%(pluses+1)) : 0;
        for(int q=0;q<np;q++) plus(&s);
        reduce_all(&s);
        for(long w=0; w<walklen; w++){
            int i,j; if(!flip(&s,&i,&j)){ plus(&s); continue; }
            steps++;
            if(reduce_local(&s,i,j) && s.R<=prank){
                if(!verify(&s)){ fprintf(stderr,"VERIFY FAIL\n"); return 2; }
                if(s.R<best){ best=s.R; char fn[80]; sprintf(fn,"best_n%d_r%d_s%llu.txt",n,s.R,(unsigned long long)seed); save(&s,fn);
                    printf("walk %lld step %lld rank %d (%lds)\n",walks,steps,s.R,(long)(time(0)-t0)); fflush(stdout);
                    if(s.R<=target) return 0; }
                pool_add(&s);
            }
            if(s.R==prank && (rnd()&1023)==0) pool_add(&s); // keep diverse same-rank schemes
        }
    }
    printf("done best %d walks %lld steps %lld pool %d\n",best,walks,steps,npool);
    return 0;
}
