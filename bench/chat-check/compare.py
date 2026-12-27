"""Compares frugl with the real tools: python compare.py FOLDER FROM TO

Reads what reference.py wrote in FOLDER/ref and runs the example chat_tokens of
frugl on the same chats. Prints the chats whose tokens differ and in how many the
masks of TRL and Unsloth are the same.
"""

import json,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
W,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
B=__file__.rsplit('/bench/',1)[0]+'/target/release/examples/chat_tokens'
R=json.load(open(W+'/models.json'))
def one(x):
    n,name=x;ref=json.load(open(f'{W}/ref/{n+1}_{name}.json'))
    if 'train' not in ref: return n,name,None,ref
    f=f'{W}/ref/chat_{n+1}_{name}.json';json.dump({'messages':ref['messages']},open(f,'w'))
    p=subprocess.run([B,R[n]['dir'],f],capture_output=True,text=True)
    return n,name,(json.loads(p.stdout) if p.returncode==0 else p.stderr.strip()[:300]),ref
same=total=0;masks={'TRL':[0,0],'Unsloth':[0,0]}
with ThreadPoolExecutor(4) as ex:
    for n,name,got,ref in ex.map(one,[(n,c) for n in range(a,b) for c in('plain','reasoning')]):
        who=f"{n+1} {R[n]['id']} {name}"
        if got is None: print(who,'the reference refuses:',ref.get('error'));continue
        total+=1
        if isinstance(got,str): print(who,'ERROR',got);continue
        ok=got['train']==ref['train'] and got['prompt']==ref['prompt'];same+=ok
        if not ok: print(who,'OTHER TOKENS',got['train']==ref['train'],got['prompt']==ref['prompt'])
        for tool,m in masks.items():
            if tool not in ref or 1 not in ref[tool]: continue
            m[1]+=1;v=got['views'].get(tool)
            good=v and v['learned']==ref[tool] and (tool=='TRL' or v['tokens']==ref['unsloth_tokens'])
            m[0]+=bool(good)
            if not good: print(who,'OTHER MASK of',tool,v and [i for i,(x,y) in enumerate(zip(v['learned'],ref[tool])) if x!=y][:12],v and len(v['learned'])-len(ref[tool]))
        w=got['faults']+[f for v in got['views'].values() for f in v['faults']]
        print(who,'faults:',len(w),*(x[:150] for x in w),sep='\n    ')
print(f'same tokens: {same} of {total} chats. Same masks: {masks}')
