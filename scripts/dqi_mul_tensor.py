"""Extract each 42-product group's bilinear tensor from a decoder slice and test it.

For a group: A-forms span U (dim a), B-forms span V (dim b). Express each product as rank-1 alpha_k beta_k^T in
bases of U, V. Outputs = row space of the (qubit x product) incidence at the end of the slice, restricted to
this group's product atoms. A tensor all of whose nonzero output slices are nonsingular is a (pre)semifield,
e.g. field multiplication."""
import sys, collections, random, pickle
import numpy as np
L=[l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith(('APPEND','REGISTER'))]
form={}; atoms={}
def atom(key):
    if key not in atoms: atoms[key]=len(atoms)+1
    return atoms[key]
def f(q):
    if q not in form: form[q]=1<<atom(('in',q))
    return form[q]
recs=[]
for i,l in enumerate(L):
    t=l.split(); c=None
    if 'if' in t: k=t.index('if'); c=t[k+1]; t=t[:k]
    o=t[0]; qs=[int(x[1:]) for x in t[1:] if x.startswith('q')]
    if o=='CX': form[qs[1]]=f(qs[1])^f(qs[0])
    elif o=='X': form[qs[0]]=f(qs[0])^1
    elif o=='SWAP': a,b=qs; form[a],form[b]=f(b),f(a)
    elif o in ('CCX',):
        a,b=qs[0],qs[1]; fa,fb=f(a)&~1,f(b)&~1
        pa=atom(('p',i)); recs.append((i,fa,fb,pa,qs[2]))
        form[qs[2]]=f(qs[2])^(1<<pa)
    elif o in ('HMR','R'): form[qs[0]]=0
final=dict(form)

def reduce_basis(vecs):
    """Return (basis list, coords function) for GF(2) span of ints."""
    piv={}  # pivot bit -> (vec, combo mask over basis idx)
    basis=[]
    for v in vecs:
        w=v; m=0
        while w:
            h=w.bit_length()-1
            if h in piv: w^=piv[h][0]; m^=piv[h][1]
            else: break
        if w:
            idx=len(basis); basis.append(v)
            piv[w.bit_length()-1]=(w, m^(1<<idx))
    def coords(v):
        w=v; m=0
        while w:
            h=w.bit_length()-1
            if h not in piv: return None
            w^=piv[h][0]; m^=piv[h][1]
        return m
    return basis, coords

def rank_rows(rows):
    b,_=reduce_basis(rows); return len(b)

# group as before
class B:
    def __init__(s): s.v=[]
    def dim_with(s,x): return rank_rows(s.v+[x])
groups=[]; cur=[]; VA=[]; VB=[]
for r in recs:
    i,fa,fb,pa,tq=r
    ok=None
    for x,y in ((fa,fb),(fb,fa)):
        if rank_rows(VA+[x])<=12 and rank_rows(VB+[y])<=12: ok=(x,y); break
    if ok is None:
        groups.append(cur); cur=[]; VA=[]; VB=[]; ok=(fa,fb)
    VA.append(ok[0]); VB.append(ok[1]); cur.append((i,ok[0],ok[1],pa,tq))
groups.append(cur)
out=[]
for gi,g in enumerate(groups):
    A=[r[1] for r in g]; Bv=[r[2] for r in g]
    ba,ca=reduce_basis(A); bb,cb=reduce_basis(Bv)
    al=[ca(x) for x in A]; be=[cb(y) for y in Bv]
    pas=[r[3] for r in g]
    # output incidence: for each qubit, which of this group's product atoms appear in its final form
    rows=[]
    for q,fm in final.items():
        m=0
        for k,pa in enumerate(pas):
            if fm>>pa&1: m|=1<<k
        if m: rows.append(m)
    ob,_=reduce_basis(rows)
    na,nb,K=len(ba),len(bb),len(g)
    # slices: output basis vector r -> matrix sum_k r_k alpha_k beta_k^T
    def slice_of(rmask):
        M=np.zeros((na,nb),np.uint8)
        for k in range(K):
            if rmask>>k&1:
                a=np.array([(al[k]>>i)&1 for i in range(na)],np.uint8); b=np.array([(be[k]>>j)&1 for j in range(nb)],np.uint8)
                M^=np.outer(a,b)
        return M
    S=[slice_of(r) for r in ob]
    def gf2rank(M):
        M=M.copy()%2; r=0; rows,cols=M.shape
        for c in range(cols):
            p=None
            for i in range(r,rows):
                if M[i,c]: p=i;break
            if p is None: continue
            M[[r,p]]=M[[p,r]]
            for i in range(rows):
                if i!=r and M[i,c]: M[i]^=M[r]
            r+=1
        return r
    rng=random.Random(1); ranks=collections.Counter()
    if S:
        for _ in range(300):
            cmb=[rng.random()<0.5 for _ in S]
            if not any(cmb): continue
            M=np.zeros_like(S[0])
            for s,c in zip(S,cmb):
                if c: M^=s
            ranks[gf2rank(M)]+=1
    print(f'group {gi}: K={K} dimA={na} dimB={nb} outdim={len(ob)} random-slice ranks {dict(ranks)}')
    out.append(dict(K=K,na=na,nb=nb,al=al,be=be,ob=ob))
pickle.dump(out,open(sys.argv[2],'wb'))
