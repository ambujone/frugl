"""The models of the kill test: python models.py FOLDER

Lists the most downloaded chat models created in December 2026 and stores the
chat template and the tokenizer of one for each different template in FOLDER.
"""
import json,os,re,sys,hashlib,urllib.request,urllib.error,time
from concurrent.futures import ThreadPoolExecutor
W=sys.argv[1];D=W+'/models';os.makedirs(D,exist_ok=True)
BAD=re.compile(r'uncens|ablit|obliter|heretic|nsfw|unbound|cyber|jailbr|decensor|med|bio|health|clinic|chem|derestrict|unfilter|-rp-|unrestrict',re.I)
def get(m,f):
    for a in range(3):
        try: return urllib.request.urlopen(f'https://huggingface.co/{m}/resolve/main/{f}',timeout=40).read()
        except urllib.error.HTTPError as e:
            if e.code==429: time.sleep(5);continue
            return None
        except Exception: time.sleep(1)
def look(m):
    i=m['id'];cfg=get(i,'tokenizer_config.json');j=get(i,'chat_template.jinja')
    if cfg is None: return m,None,None
    if j is None:
        try:
            c=json.loads(cfg).get('chat_template')
            if isinstance(c,list): c=next((x['template'] for x in c if x['name']=='default'),None)
            j=c.encode() if c else None
        except Exception: j=None
    return m,cfg,j
B="https://huggingface.co/api/models?sort=downloads&direction=-1&limit=1000&filter=conversational&expand[]=createdAt&expand[]=downloads&expand[]=gated&expand[]=tags"
out=[];url=B;n=0;t0=time.time()
while url and n<14 and time.time()-t0<240:
    try: r=urllib.request.urlopen(url,timeout=60)
    except urllib.error.HTTPError as e:
        print(e.code,e.headers.get("Retry-After"),flush=True);time.sleep(min(60,int(e.headers.get("Retry-After") or 20)+1));continue
    d=json.load(r);n+=1
    out+=[m for m in d if m['createdAt']>='2026-12-01']
    m=re.search(r'<([^>]+)>; rel="next"',r.headers.get('Link') or '');url=m and m[1]
    last=d[-1]['downloads']
print(n,'pages',len(out),'models of December, down to downloads',last)
json.dump(out,open(W+'/dec.json','w'))
L=[m for m in json.load(open(W+'/dec.json')) if not m.get('gated') and 'gguf' not in m['tags'] and not BAD.search(m['id'])]
L=list({m['id']:m for m in L}.values())
L.sort(key=lambda m:-m['downloads'])
seen={};out=[]
print(len(L),'candidates')
t0=time.time()
with ThreadPoolExecutor(24) as ex:
    for k in range(0,len(L),72):
        for m,cfg,j in ex.map(look,L[k:k+72]):
            if not j: continue
            h=hashlib.sha256(j).hexdigest()
            if h in seen: seen[h].append(m['id']);continue
            seen[h]=[m['id']];out.append((m,cfg,j,h))
        if len(out)>=45 or time.time()-t0>70: break
def save(x):
    m,cfg,j,h=x;d=f"{D}/{m['id'].replace('/','__')}";tk=get(m['id'],'tokenizer.json')
    if tk is None: return None
    os.makedirs(d,exist_ok=True)
    open(d+'/tokenizer.json','wb').write(tk);open(d+'/tokenizer_config.json','wb').write(cfg);open(d+'/chat_template.jinja','wb').write(j)
    for f in ('config.json','generation_config.json','special_tokens_map.json'):
        b=get(m['id'],f)
        if b: open(d+'/'+f,'wb').write(b)
    return dict(id=m['id'],created=m['createdAt'],downloads=m['downloads'],sha=h,tk=hashlib.sha256(tk).hexdigest()[:12],copies=len(seen[h]),dir=d)
with ThreadPoolExecutor(12) as ex: R=[r for r in ex.map(save,out[:42]) if r]
json.dump(R,open(W+'/models.json','w'),indent=1)
for i,r in enumerate(R): print(i+1,r['created'][:10],r['downloads'],r['id'],r['sha'][:8],r['tk'],r['copies'])
