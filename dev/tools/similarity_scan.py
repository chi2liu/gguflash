# Mechanical similarity scan between this code base and another source tree (used to document independent authorship).
# usage: python3 similarity_scan.py OUR_RUNTIME_DIR OTHER_RUNTIME_DIR
# Reports identical normalized lines (>= 30 chars), identical 4-line windows, and shared long identifiers.
import os,re,sys,collections
def files(root,exts):
    for d,_,fs in os.walk(root):
        for f in fs:
            if f.endswith(exts): yield os.path.join(d,f)
def norm(l): return re.sub(r'\s+',' ',re.sub(r'//.*$','',l)).strip()
def load(root,exts):
    out={}
    for p in files(root,exts):
        out[p]=[norm(l) for l in open(p,errors='ignore')]
    return out
ours=load(sys.argv[1],('.cu','.cuh','.h','.cpp','.inc'))
theirs=load(sys.argv[2],('.cpp','.hpp','.h','.mm','.metal','.m','.cc'))
print("our files",len(ours),"lines",sum(map(len,ours.values())),"| other files",len(theirs),"lines",sum(map(len,theirs.values())))
# 1. shared normalized lines (len>=30, not boilerplate)
idx=collections.defaultdict(list)
for p,ls in theirs.items():
    for i,l in enumerate(ls):
        if len(l)>=30: idx[l].append((p,i+1))
hits=[]
for p,ls in ours.items():
    for i,l in enumerate(ls):
        if len(l)>=30 and l in idx: hits.append((p,i+1,l,idx[l][0]))
print("shared lines (>=30 chars):",len(hits))
for h in hits[:60]: print("  ",h[0].replace(sys.argv[1],''),h[1],"|",h[2][:90],"<-",h[3][0].replace(sys.argv[2],''),h[3][1])
# 2. 4-line shingles of non-trivial lines
def sh(ls,k=4):
    ne=[(i,l) for i,l in enumerate(ls) if len(l)>3]
    for j in range(len(ne)-k+1):
        yield tuple(x[1] for x in ne[j:j+k]), ne[j][0]+1
tidx={}
for p,ls in theirs.items():
    for s,i in sh(ls): tidx.setdefault(s,(p,i))
sh_hits=[(p,i,tidx[s]) for p,ls in ours.items() for s,i in sh(ls) if s in tidx]
print("shared 4-line shingles:",len(sh_hits))
for p,i,t in sh_hits[:30]: print("  ",p.replace(sys.argv[1],''),i,"<-",t[0].replace(sys.argv[2],''),t[1])
# 3. distinctive identifiers (>=9 chars, containing _ or camelCase) present in both
idre=re.compile(r'[A-Za-z_][A-Za-z_0-9]{8,}')
def ids(d):
    c=collections.Counter()
    for ls in d.values():
        for l in ls: c.update(set(idre.findall(l)))
    return c
a,b=ids(ours),ids(theirs)
common=[w for w in a if w in b]
std={'__forceinline__','__launch_bounds__','threadIdx','blockIdx','blockDim','uint32_t','uint64_t','size_t','nullptr','namespace','constexpr','static_cast','reinterpret_cast','cudaStream_t','const_cast','__syncthreads','__shfl_xor_sync','__shfl_down_sync','__shfl_sync','include','pragma','define','ifndef','endif','fprintf','stderr','std::string','threadgroup'}
common=[w for w in common if w not in std and not w.startswith('__')]
print("common long identifiers:",len(common)); print(sorted(common))
