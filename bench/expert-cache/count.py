# Replays the traced experts through one cache, as MARKS.md says.
import sys
from collections import OrderedDict, defaultdict, Counter
rows=[tuple(map(int,l.split())) for l in open(sys.argv[1])]
E=40*256; EXP=3*2048*512*18/32
def lru(slots, first=1, cold=False):
    c=OrderedDict(); hit=n=0; missdist=[]; cur=None
    for r in rows:
        t,new,pos,l=r[:4]
        if cold and t!=cur: c.clear(); cur=t
        # the picks of one kernel stay until it has run
        ids=[l*256+e for e in r[4:]]
        for e in ids:
            h=e in c
            if h: c.move_to_end(e)
            if new and t>=first: n+=1; hit+=h
        for e in ids:
            if e not in c: c[e]=1
            c.move_to_end(e)
        while len(c)>slots: c.popitem(last=False)
    return hit/max(n,1), n
def top(slots, first=1):
    f=Counter()
    for r in rows:
        for e in r[4:]: f[r[3]*256+e]+=1
    keep={e for e,_ in f.most_common(slots)}
    h=n=0
    for r in rows:
        if r[1] and r[0]>=first:
            for e in r[4:]: n+=1; h+= r[3]*256+e in keep
    return h/n
if __name__=='__main__':
    used={r[3]*256+e for r in rows for e in r[4:]}
    print('uses',len(rows)*8,'different experts',len(used),'of',E)
    slots=int(sys.argv[2])
    print('GiB   share  LRU    best fixed set (hindsight)')
    for s in sorted([512,1024,2048,3072,4096,5120,6144,8192,E,slots]):
        a,n=lru(s); print(f'{s*EXP/2**30:5.2f} {s/E:6.1%} {a:6.2%} {top(s):6.2%}', '<- 13 GiB budget' if s==slots else '')
    h,n=lru(slots); hc,_=lru(slots,0,True)
    print('counted uses',n,'decides',h,'cold start each text',hc)
    # The model of a token, as MARKS.md writes it.
    BYTES, LAUNCHES = 2035.5e6, 2417 + 30
    gpu, ask = BYTES / 80e9 + LAUNCHES * 5e-6, 40 * 50e-6
    cpu = BYTES / 10e9
    miss = (1 - h) * 320
    print(f'misses a token {miss:.2f}, GPU {gpu*1e3:.1f} ms, asking {ask*1e3:.1f} ms, CPU path {1/cpu:.2f} tokens/s')
    for name, t in [('copy at 6 GB/s', miss*EXP/6e9), ('copy at 12 GB/s', miss*EXP/12e9), ('CPU at 10 GB/s', miss*EXP/10e9 + ask)]:
        s = gpu + ask + t
        print(f'{name:16} {t*1e3:5.1f} ms  {1/s:5.1f} tokens/s  {cpu/s:4.1f} x CPU path')
