"""What the real tools give for the chats: python reference.py FOLDER FROM TO PART

Run it next to killtest.py with the same packages. compare.py reads the files.
"""
import sys
from killtest import *
a,b,s=map(int,sys.argv[2:5]);R=json.load(open(W+'/models.json'));os.makedirs(W+'/ref',exist_ok=True)
for n in list(range(a,b))[s::4]:
    r=R[n];t=tokenizer(r['dir']);t.chat_template=open(r['dir']+'/chat_template.jinja').read()
    for name in('plain','reasoning'):
        ch=chat(name=='reasoning')
        try: ids(t,ch)
        except Exception: ch=chat(name=='reasoning',False)
        o={'messages':ch}
        try:
            o['train']=ids(t,ch);o['prompt']=ids(t,ch[:-1],add_generation_prompt=True)
            if 'generation' in t.chat_template:
                try:o['TRL']=list(t.apply_chat_template(ch,tokenize=True,return_dict=True,return_assistant_tokens_mask=True)["assistant_masks"])
                except Exception as e:o['trl_error']=repr(e)[:200]
            text=t.apply_chat_template(ch,tokenize=False);bos=t.bos_token
            u=list(t(text,add_special_tokens=not(bos and text.startswith(bos)))["input_ids"]);o['unsloth_tokens']=u
            try:o['Unsloth']=[int(x!=-100) for x in train_on_responses_only(None,tokenizer=t,return_function=True)({"input_ids":[u]})["labels"][0]]
            except Exception as e:o['unsloth_error']=repr(e)[:200]
        except Exception as e:o['error']=repr(e)[:300]
        json.dump(o,open(f'{W}/ref/{n+1}_{name}.json','w'),ensure_ascii=False)
