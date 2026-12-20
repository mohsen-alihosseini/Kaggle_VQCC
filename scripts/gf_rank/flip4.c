// Flip-graph search for multiplication in F_{4^n} over F_4 (n <= 8).
// F4 vector packing: uint16, lo plane bits 0..7, hi plane bits 8..15; element = lo + hi*w, w^2 = w + 1.
// Terms (a,b,c) with a,b normalized (first nonzero coord = 1), scalars pushed into c.
// usage: flip4 n f0 f1 .. f_{n-1} seed target maxsec walklen pluses   (f = monic irreducible, low->high, codes 0..3)
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#define MAXR 200
#define POOL 256
typedef uint16_t vec;
typedef struct { int R; vec a[MAXR], b[MAXR], c[MAXR]; } Scheme;
static int n; static int fpoly[9];
static vec T[8][8];
static uint64_t rs;
static inline uint64_t rnd(void){ rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static const int MUL[4][4]={{0,0,0,0},{0,1,2,3},{0,2,3,1},{0,3,1,2}};
static const int INV[4]={0,1,3,2};
static inline int get(vec v,int i){ return ((v>>i)&1) | (((v>>(8+i))&1)<<1); }
static inline vec setc(vec v,int i,int x){ v&=~((1u<<i)|(1u<<(8+i))); return v | ((x&1)<<i) | (((x>>1)&1)<<(8+i)); }
static inline vec scal(vec v,int s){
    vec lo=v&0xFF, hi=(v>>8)&0xFF;
    if(s==0) return 0; if(s==1) return v;
    if(s==2) return (vec)(hi | ((lo^hi)<<8));
    return (vec)((lo^hi) | (lo<<8));
}
static inline int lead(vec v){ vec m=(v|(v>>8))&0xFF; if(!m) return -1; return __builtin_ctz(m); }
static inline int normv(vec *v){ int i=lead(*v); if(i<0) return 0; int s=get(*v,i); *v=scal(*v,INV[s]); return s; }
static inline vec norm_copy(vec v){ normv(&v); return v; }
static void polymul_reduce(int *r,int len){ // r has len coeffs, reduce mod f (monic deg n)
    for(int k=len-1;k>=n;k--){ int c=r[k]; if(!c) continue; for(int i=0;i<=n;i++) r[k-n+i]^=MUL[c][fpoly[i]]; }
}
static int verify(Scheme *s){
    for(int i=0;i<n;i++) for(int j=0;j<n;j++){
        vec x=0; for(int r=0;r<s->R;r++){ int sc=MUL[get(s->a[r],i)][get(s->b[r],j)]; if(sc) x^=scal(s->c[r],sc); }
        if(x!=T[i][j]) return 0;
    }
    return 1;
}
static void del(Scheme *s,int k){ s->R--; s->a[k]=s->a[s->R]; s->b[k]=s->b[s->R]; s->c[k]=s->c[s->R]; }
static void fixterm(Scheme *s,int k){ int x=normv(&s->a[k]); int y=normv(&s->b[k]); s->c[k]=scal(s->c[k],MUL[x][y]); }
static int zeroterm(Scheme *s,int k){ return !s->a[k]||!s->b[k]||!s->c[k]; }

// group reduction for factor type t (0=a,1=b,2=c) and normalized value v
static int reduce_group(Scheme *s,int t,vec v){
    int idx[MAXR],m=0; vec U[MAXR],V[MAXR];
    for(int k=0;k<s->R;k++){
        vec x = t==0?s->a[k]:(t==1?s->b[k]:s->c[k]);
        vec nx=x; int sc=normv(&nx); if(nx!=v) continue;
        // term = v (x) U (x) V with scalar sc folded into U
        if(t==0){ U[m]=s->b[k]; V[m]=scal(s->c[k],sc); }      // a = sc*v? a normalized => sc=1
        else if(t==1){ U[m]=s->a[k]; V[m]=scal(s->c[k],sc); }
        else { U[m]=scal(s->a[k],sc); V[m]=s->b[k]; }
        idx[m++]=k;
    }
    if(m<2) return 0;
    vec M[8]; memset(M,0,sizeof M);
    for(int q=0;q<m;q++) for(int p=0;p<n;p++){ int x=get(U[q],p); if(x) M[p]^=scal(V[q],x); }
    // elimination with coefficient tracking over F4 (coef vectors packed like vec, indexed by basis id)
    vec basis[8], red[8], redc[8]; int piv[8], nb=0; vec coef[8];
    for(int p=0;p<n;p++){
        vec w=M[p], cm=0;
        for(int l=0;l<nb;l++){ int x=get(w,piv[l]); if(x){ w^=scal(red[l],x); cm^=scal(redc[l],x); } }
        if(w){ int h=lead(w); int x=get(w,h); int ix=INV[x];
            basis[nb]=M[p]; red[nb]=scal(w,ix); redc[nb]=scal(cm ^ setc(0,nb,1), ix); piv[nb]=h;
            coef[p]=setc(0,nb,1); nb++; }
        else coef[p]=cm;
    }
    if(nb>=m) return 0;
    for(int q=m-1;q>=0;q--) del(s,idx[q]);
    for(int l=0;l<nb;l++){
        vec u=0; for(int p=0;p<n;p++) u=setc(u,p,get(coef[p],l));
        if(!u||!basis[l]) continue;
        int R=s->R;
        if(t==0){ s->a[R]=v; s->b[R]=u; s->c[R]=basis[l]; }
        else if(t==1){ s->b[R]=v; s->a[R]=u; s->c[R]=basis[l]; }
        else { s->c[R]=v; s->a[R]=u; s->b[R]=basis[l]; }
        s->R++; fixterm(s,R);
    }
    return 1;
}
static void reduce_all(Scheme *s){
    int ch=1;
    while(ch){ ch=0;
        for(int k=0;k<s->R;k++) if(zeroterm(s,k)){ del(s,k); k--; ch=1; }
        for(int t=0;t<3 && !ch;t++) for(int k=0;k<s->R && !ch;k++){
            vec x = t==0?s->a[k]:(t==1?s->b[k]:norm_copy(s->c[k]));
            if(reduce_group(s,t,x)) ch=1; }
    }
}
static void plus(Scheme *s){
    // a b c + a' b' c' = (a+a') b c + a' (b+b') c + a' b' (c+c')   (char 2), roles rotated
    int p=rnd()%s->R, q=rnd()%s->R; if(p==q) q=(p+1)%s->R;
    vec a=s->a[p],b=s->b[p],c=s->c[p],a2=s->a[q],b2=s->b[q],c2=s->c[q]; int R=s->R;
    int t=rnd()%3;
    if(t==0){ s->a[p]=a^a2; s->a[q]=a2; s->b[q]=b^b2; s->c[q]=c; s->a[R]=a2; s->b[R]=b2; s->c[R]=c^c2; }
    else if(t==1){ s->b[p]=b^b2; s->b[q]=b2; s->c[q]=c^c2; s->a[q]=a; s->b[R]=b2; s->c[R]=c2; s->a[R]=a^a2; }
    else { s->c[p]=c^c2; s->c[q]=c2; s->a[q]=a^a2; s->b[q]=b; s->c[R]=c2; s->a[R]=a2; s->b[R]=b^b2; }
    s->R++; fixterm(s,p); fixterm(s,q); fixterm(s,R);
}
static int flip(Scheme *s,int *oi,int *oj){
    int idx[MAXR];
    for(int tries=0;tries<64;tries++){
        int i=rnd()%s->R, t=rnd()%3, m=0;
        vec xi = t==0?s->a[i]:(t==1?s->b[i]:norm_copy(s->c[i]));
        for(int k=0;k<s->R;k++){ if(k==i) continue;
            vec xk = t==0?s->a[k]:(t==1?s->b[k]:norm_copy(s->c[k])); if(xk==xi) idx[m++]=k; }
        if(!m) continue;
        int j=idx[rnd()%m]; int mu=1+rnd()%3; int sw=rnd()&1;
        if(t==2){ // c_i = lam c_j : move lam into a_i so both share c_j exactly
            vec ci=s->c[i], cj=s->c[j]; int li=normv(&ci), lj=normv(&cj); int lam=MUL[li][INV[lj]];
            s->a[i]=scal(s->a[i],lam); s->c[i]=s->c[j];
            if(!sw){ s->a[i]^=scal(s->a[j],mu); s->b[j]^=scal(s->b[i],mu); }
            else   { s->b[i]^=scal(s->b[j],mu); s->a[j]^=scal(s->a[i],mu); }
        } else if(t==0){
            if(!sw){ s->b[i]^=scal(s->b[j],mu); s->c[j]^=scal(s->c[i],mu); }
            else   { s->c[i]^=scal(s->c[j],mu); s->b[j]^=scal(s->b[i],mu); }
        } else {
            if(!sw){ s->a[i]^=scal(s->a[j],mu); s->c[j]^=scal(s->c[i],mu); }
            else   { s->c[i]^=scal(s->c[j],mu); s->a[j]^=scal(s->a[i],mu); }
        }
        fixterm(s,i); fixterm(s,j); *oi=i; *oj=j; return 1;
    }
    return 0;
}
static void save(Scheme *s,const char *fn){
    FILE *f=fopen(fn,"w"); fprintf(f,"%d %d\n",s->R,n);
    for(int r=0;r<s->R;r++) fprintf(f,"%u %u %u\n",s->a[r],s->b[r],s->c[r]); fclose(f);
}
static Scheme pool[POOL]; static int npool=0, prank=1<<30;
static void pool_add(Scheme *s){
    if(s->R<prank){ prank=s->R; npool=0; }
    if(s->R>prank) return;
    if(npool<POOL) pool[npool++]=*s; else pool[rnd()%POOL]=*s;
}
int main(int argc,char**argv){
    n=atoi(argv[1]); for(int i=0;i<n;i++) fpoly[i]=atoi(argv[2+i]); fpoly[n]=1;
    uint64_t seed=strtoull(argv[2+n],0,10); int target=atoi(argv[3+n]); int maxsec=atoi(argv[4+n]);
    long walklen=atol(argv[5+n]); int pluses=atoi(argv[6+n]);
    rs=seed*0x9E3779B97F4A7C15ULL+12345; for(int i=0;i<10;i++) rnd();
    for(int i=0;i<n;i++) for(int j=0;j<n;j++){ int r[16]={0}; r[i+j]=1; polymul_reduce(r,2*n-1); vec v=0; for(int k=0;k<n;k++) v=setc(v,k,r[k]); T[i][j]=v; }
    static Scheme s; s.R=0;
    for(int i=0;i<n;i++) for(int j=0;j<n;j++){ s.a[s.R]=setc(0,i,1); s.b[s.R]=setc(0,j,1); s.c[s.R]=T[i][j]; s.R++; }
    if(!verify(&s)){ fprintf(stderr,"bad start\n"); return 1; }
    reduce_all(&s); if(!verify(&s)){ fprintf(stderr,"bad reduce\n"); return 1; }
    pool_add(&s);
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
            int before=s.R; reduce_all(&s);
            if(s.R<before && s.R<=prank){
                if(!verify(&s)){ fprintf(stderr,"VERIFY FAIL\n"); return 2; }
                if(s.R<best){ best=s.R; char fn[80]; sprintf(fn,"best4_n%d_r%d_s%llu.txt",n,s.R,(unsigned long long)seed); save(&s,fn);
                    printf("walk %lld step %lld rank %d (%lds)\n",walks,steps,s.R,(long)(time(0)-t0)); fflush(stdout);
                    if(s.R<=target) return 0; }
                pool_add(&s);
            }
            if(s.R==prank && (rnd()&1023)==0) pool_add(&s);
        }
    }
    printf("done best %d walks %lld steps %lld pool %d\n",best,walks,steps,npool);
    return 0;
}
