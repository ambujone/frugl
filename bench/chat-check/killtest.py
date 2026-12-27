"""The kill test of MARKS.md: python killtest.py FOLDER FROM TO PART

Needs transformers, trl, torch and unsloth_zoo and the folder that models.py
wrote. PART is 0 to 3, so that four run at once. Writes kill_FROM_PART.json.
"""
import os,sys,json,traceback
os.environ.update(UNSLOTH_IS_PRESENT="1",UNSLOTH_ZOO_SKIP_GPU_INIT="1",UNSLOTH_ZOO_DISABLE_GPU_INIT="1",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",UNSLOTH_DISABLE_AUTO_UPDATES="1")
import logging;logging.disable(logging.ERROR)
from transformers import AutoTokenizer,PreTrainedTokenizerFast
from trl.chat_template_utils import get_training_chat_template
from unsloth_zoo.dataset_utils import train_on_responses_only
W=sys.argv[1]
SYS="You help the office of a small printing company. Answer in one short sentence."
Q1="When is invoice 2041 due?"
A1="Invoice 2041 is due on 15 January."
R1="The invoice is dated 16 December and the terms are 30 days."
Q2="Write a Python line that adds 19% tax to `net`."
A2="Use `gross = round(net * 1.19, 2)` for that."
R2="19% tax means multiplying by 1.19, then rounding to cents."
def chat(reasoning,system=True):
    m=[{"role":"system","content":SYS}] if system else []
    m+=[{"role":"user","content":Q1},{"role":"assistant","content":A1},{"role":"user","content":Q2},{"role":"assistant","content":A2}]
    if reasoning: m[-3]["reasoning_content"]=R1;m[-1]["reasoning_content"]=R2
    return m
def tokenizer(d):
    try: return AutoTokenizer.from_pretrained(d)
    except Exception: return PreTrainedTokenizerFast.from_pretrained(d)
def ids(t,m,**k): return list(t.apply_chat_template(m,tokenize=True,return_dict=True,**k)["input_ids"])
def judge(t,prompt,train,mask,chat):
    """The faults a, b, c and d of MARKS.md for the last reply."""
    out={}
    p=0
    while p<min(len(prompt),len(train)) and prompt[p]==train[p]: p+=1
    if p<len(prompt): out['a']=[t.decode(prompt[p:])[:80],t.decode(train[p:])[:80]]
    if mask is not None:
        # tokens of the last run that the prompt holds: only inside the part that starts the last reply
        last=[i for i,x in enumerate(mask) if x]
        if not last: out['b0']='nothing is learned'
        else:
            start=last[-1]
            while start>0 and mask[start-1]: start-=1
            if start<p: out['b']=t.decode(train[start:p])
            text=t.decode(train)
            # the token that ends the reply: the first special token after the content of the last reply
            k=len(train)
            while k and A2 not in t.decode(train[k-1:]): k-=1
            end=None;j=k-1
            while j<len(train) and A2 not in t.decode(train[k-1:j+1]): j+=1
            added=set(t.get_added_vocab().values())|set(t.all_special_ids)
            for q in range(j+1,len(train)):
                if train[q] in added: end=q;break
                if t.decode([train[q]]).strip(): break
            if end is None: out['c']='no token ends the reply'
            elif not mask[end]: out['c']=t.decode([train[end]])
    text=t.decode(train)
    lost=[m[k] for m in chat for k in('content','reasoning_content') if m.get(k) and m[k] not in text and (k=='content' or m is chat[-1])]
    if lost: out['d']=lost
    return out
def one(r):
    res=dict(id=r['id'],created=r['created'][:10],downloads=r['downloads'],runs={})
    t=tokenizer(r['dir']);t.chat_template=open(r['dir']+'/chat_template.jinja').read()
    for name,reason in(('plain',0),('reasoning',1)):
        ch=chat(reason)
        try: ids(t,ch)
        except Exception as e:
            res['system']=str(e)[:90];ch=chat(reason,False)
        try: prompt=ids(t,ch[:-1],add_generation_prompt=True)
        except Exception as e: res['runs'][name]={'error':repr(e)[:200]};continue
        o={'prompt_tail':t.decode(prompt[-12:])}
        try:
            tt=get_training_chat_template(t,require_prefix_preservation=False)
            e=t.apply_chat_template(ch,tokenize=True,return_dict=True,return_assistant_tokens_mask=True,chat_template=tt)
            mask=list(e["assistant_masks"]);o['trl_markers']=1 in mask
            o['trl']=judge(t,prompt,list(e["input_ids"]),mask if 1 in mask else None,ch)
        except Exception as e: o['trl']={'error':repr(e)[:200]}
        try:
            text=t.apply_chat_template(ch,tokenize=False);bos=t.bos_token
            train=list(t(text,add_special_tokens=not(bos and text.startswith(bos)))["input_ids"])
            try:
                f=train_on_responses_only(None,tokenizer=t,return_function=True)
                lab=f({"input_ids":[train]})["labels"][0];mask=[int(x!=-100) for x in lab]
            except Exception as e: mask=None;o['unsloth_mask_error']=repr(e)[:160]
            o['unsloth']=judge(t,prompt,train,mask,ch)
        except Exception as e: o['unsloth']={'error':repr(e)[:200]}
        res['runs'][name]=o
    return res
if __name__=='__main__':
    R=json.load(open(W+'/models.json'));a,b,s,out=int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),[]
    for r in R[a:b][s::4]:
        try: out.append(one(r))
        except Exception as e: out.append(dict(id=r['id'],error=repr(e)[:300]))
    json.dump(out,open(f'{W}/kill_{a}_{s}.json','w'),indent=1,ensure_ascii=False)
