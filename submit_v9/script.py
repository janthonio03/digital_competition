import json,re,os,pickle,time,zipfile,shutil,warnings,gc,sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import f1_score, classification_report

ACTIONS=["read_file","grep_search","list_directory","glob_pattern","edit_file","write_file","apply_patch","run_bash","run_tests","lint_or_typecheck","ask_user","plan_task","web_search","respond_only"]
A2I={a:i for i,a in enumerate(ACTIONS)}

def clean(x):
    if x is None: return ''
    if not isinstance(x,str): x=str(x)
    return x.replace('\n',' ').replace('\r',' ')
def norm_space(x): return re.sub(r'\s+',' ',x).strip()
def path_tokens(p):
    p=clean(p).lower(); parts=re.split(r"[\\/._\-]+",p); toks=[p]
    toks += [f"path_{q}" for q in parts if q]
    if '.' in p: toks.append('ext_'+p.rsplit('.',1)[-1].lower())
    return ' '.join(toks)
def qbin(v,size,cap):
    try: v=float(v)
    except Exception: v=0
    return min(int(v//size),cap)
def meta_parts(sample):
    meta=sample.get('session_meta',{}) or {}; ws=meta.get('workspace',{}) or {}; lm=ws.get('language_mix',{}) or {}; open_files=ws.get('open_files',[]) or []
    ti=meta.get('turn_index',0)
    parts=[f"tier_{meta.get('user_tier','')}",f"pref_{meta.get('language_pref','')}",f"turn_{ti}",f"turn2_{qbin(ti,2,8)}",f"turn3_{qbin(ti,3,6)}",f"turn_early_{int(float(ti or 0)<=2)}",f"turn_late_{int(float(ti or 0)>=8)}",
           f"budget_{qbin(meta.get('budget_tokens_remaining',0),10000,30)}",f"budget2_{qbin(meta.get('budget_tokens_remaining',0),25000,12)}",f"elapsed_{qbin(meta.get('elapsed_session_sec',0),300,20)}",f"elapsed2_{qbin(meta.get('elapsed_session_sec',0),120,40)}",
           f"loc_{qbin(ws.get('loc',0),3000,30)}",f"loc2_{qbin(ws.get('loc',0),10000,12)}",f"dirty_{ws.get('git_dirty','')}",f"ci_{ws.get('last_ci_status','')}",f"open_{min(len(open_files),10)}"]
    if lm:
        try: parts.append('toplang_'+str(max(lm.items(),key=lambda kv:kv[1])[0]))
        except Exception: pass
    for k,v in lm.items():
        try: r=round(float(v),1); r2=round(float(v),2)
        except Exception: r=r2='x'
        parts += [f"lang_{k}",f"lang_{k}_{r}",f"lang2_{k}_{r2}"]
    for p in open_files[-8:]: parts.append(path_tokens(p))
    return parts
def hist(sample):
    users=[]; acts=[]; args=[]; results=[]
    for h in sample.get('history',[]) or []:
        role=h.get('role')
        if role=='user': users.append(clean(h.get('content','')))
        elif role=='assistant_action':
            a=clean(h.get('name','')); acts.append(a); d=h.get('args',{}) or {}; ap=[]
            if isinstance(d,dict):
                for k,v in d.items():
                    sv=clean(v); ap.append(f"argkey_{k}"); ap.append(f"arg_{k}_{sv}")
                    if k in ('path','file','target','scope','pattern','command','cmd','query','glob'):
                        ap.append(path_tokens(sv))
            args.append(' '.join(ap)); results.append(clean(h.get('result_summary','')))
    return users,acts,args,results
def action_tokens(acts):
    parts=[]
    for i,a in enumerate(acts): parts += [f"act_{a}",f"actpos_{i}_{a}"]
    if acts:
        parts.append('last_'+acts[-1])
        for k in range(2,7):
            if len(acts)>=k: parts.append(f"last{k}_"+'_'.join(acts[-k:]))
        for a,b in zip(acts,acts[1:]): parts.append(f"trans_{a}_{b}")
        parts.append('act_count_'+str(len(acts)))
    else: parts.append('no_history')
    return parts
def result_tags(results):
    text=' '.join(results[-3:]).lower(); tags=[]
    pats={'res_fail':r'fail|failed|error|traceback|exception|not pass|red|실패|오류','res_pass':r'pass|passed|success|green|ok|no issues|성공|통과','res_missing':r'not found|missing|없|cannot find|no such','res_empty':r'empty|no results|0 results|nothing','res_tests':r'test|pytest|suite|spec','res_lint':r'lint|type|mypy|eslint|tsc','res_diff':r'patched|updated|modified|changed|edit|수정'}
    for k,p in pats.items():
        if re.search(p,text): tags.append(k)
    return tags
def norm_prompt_text(x):
    x=clean(x).lower(); x=re.sub(r'`[^`]{1,120}`','`X`',x)
    x=re.sub(r'\b[\w./\\-]+\.(py|js|ts|tsx|jsx|json|md|txt|yaml|yml|toml|sql|rs|go|java|cpp|c|h|hpp|css|html|sh|ini|cfg|lock)\b',' FILE ',x)
    x=re.sub(r'(/[\w./-]+)',' PATH ',x); x=re.sub(r'\b\d+\b',' N ',x)
    return norm_space(x)
def kw_tokens(sample):
    x=norm_prompt_text(sample.get('current_prompt','')); toks=[]
    pats={"kw_test":r'\b(test|tests|pytest|suite|spec|regression)\b|테스트|검증|돌려',"kw_lint":r'\b(lint|typecheck|type-check|mypy|eslint|tsc|typing)\b|타입|린트',"kw_web":r'\b(web|online|internet|latest|docs?|documentation|current|recent|검색|웹|최신)\b',"kw_ask":r'\?|\b(ask|clarify|confirm|which|whether|what do you need)\b|어떤|무엇|질문|물어|확인해',"kw_plan":r'\b(plan|steps|approach|strategy|outline|before|first)\b|계획|접근|방향|먼저',"kw_edit":r'\b(fix|modify|change|update|edit|patch|refactor|implement|adjust)\b|고쳐|수정|변경|구현',"kw_create":r'\b(create|new file|add file|write a new|generate)\b|새 파일|만들',"kw_search":r'\b(find|grep|search|look for|locate|where)\b|찾|검색',"kw_list":r'\b(list|directory|tree|ls|files?)\b|목록|디렉토리|파일들',"kw_read":r'\b(read|open|inspect|show me|look at|view)\b|읽|열어|보여|살펴',"kw_run":r'\b(run|execute|command|bash|shell|script)\b|실행|명령'}
    for k,p in pats.items():
        if re.search(p,x): toks.append(k)
    return toks or ['kw_none']
def build_cml(sample):
    users,acts,args,results=hist(sample); cur=clean(sample.get('current_prompt',''))
    return ' '.join(['CUR '+cur,'CUR2 '+cur,'META '+' '.join(meta_parts(sample)),'KW '+' '.join(kw_tokens(sample)),'LAST '+' '.join(action_tokens(acts)[-30:]),'RTAG '+' '.join(result_tags(results)),'LASTRES '+' '.join(results[-2:]),'LASTARG '+' '.join(args[-2:])])
def build_pm(sample):
    users,acts,args,results=hist(sample); cur=clean(sample.get('current_prompt',''))
    return ' '.join(['CUR '+cur,'META '+' '.join(meta_parts(sample)),'KW '+' '.join(kw_tokens(sample)),'ACTIONS '+' '.join(action_tokens(acts)),'ARGS '+' '.join(args[-8:]),'RESULTS '+' '.join(results[-8:]),'RTAG '+' '.join(result_tags(results))])
def build_prompt(sample): return clean(sample.get('current_prompt','')) + ' ' + ' '.join(kw_tokens(sample))
def build_compact(sample):
    users,acts,args,results=hist(sample); cur=norm_prompt_text(sample.get('current_prompt',''))
    return ' '.join(['CUR '+cur,'META '+' '.join(meta_parts(sample)),'KW '+' '.join(kw_tokens(sample)),'ACTIONS '+' '.join(action_tokens(acts)[-25:]),'RTAG '+' '.join(result_tags(results))])
def build_char(sample):
    users,acts,args,results=hist(sample)
    return norm_space(clean(sample.get('current_prompt',''))+' \n '+' '.join(action_tokens(acts)[-24:])+' \n '+' '.join(results[-3:])+' \n '+' '.join(args[-2:])+' \n '+' '.join(meta_parts(sample)))
BUILDERS={'cml':build_cml,'compact':build_compact,'pm':build_pm,'prompt':build_prompt,'char':build_char}

def key_for(sample,kind):
    users,acts,args,results=hist(sample); meta=sample.get('session_meta',{}) or {}; ws=meta.get('workspace',{}) or {}; lm=ws.get('language_mix',{}) or {}
    last=acts[-1] if acts else 'NONE'; last2='_'.join(acts[-2:]) if len(acts)>=2 else 'NONE2'; ti=qbin(meta.get('turn_index',0),2,8); ti1=meta.get('turn_index',0); ci=ws.get('last_ci_status',''); dirty=ws.get('git_dirty','')
    top=''
    if lm:
        try: top=max(lm.items(),key=lambda kv:kv[1])[0]
        except Exception: pass
    k='+'.join(kw_tokens(sample)); rt='+'.join(result_tags(results)) or 'nores'; hc=len(sample.get('history',[]) or [])
    if kind=='kw_last_turn': return (k,last,ti)
    if kind=='kw_last2_turn': return (k,last2,ti)
    if kind=='result_last': return (rt,last,ci,dirty)
    if kind=='meta_last': return (last,ti,ci,dirty,top)
    if kind=='turn_only': return (ti1,ci,dirty,top)
    if kind=='last_ci_dirty': return (last,ci,dirty,ti)
    if kind=='hist_kw_last': return (min(hc,12),k,last,ci)
    if kind=='template': return (norm_prompt_text(sample.get('current_prompt',''))[:160],last,ti,ci,dirty)
    return (last,)
def norm_scores(z):
    z=np.asarray(z,dtype=np.float32); z=z-z.mean(1,keepdims=True); z=z/(z.std(1,keepdims=True)+1e-6); return z
def aligned_scores(clf,X,n):
    if hasattr(clf,'decision_function'): z=clf.decision_function(X)
    elif hasattr(clf,'predict_log_proba'): z=clf.predict_log_proba(X)
    else: z=clf.predict_proba(X)
    if z.ndim==1: z=np.vstack([-z,z]).T
    out=np.zeros((n,len(ACTIONS)),np.float32)
    for j,c in enumerate(clf.classes_):
        ci=A2I[c] if isinstance(c,str) else int(c); out[:,ci]=z[:,j]
    return norm_scores(out)
def fit_prior(train_samples,y_idx,kind,min_count=1,smooth=0.5):
    glob=Counter(y_idx); gp=np.array([glob.get(i,0)+smooth for i in range(len(ACTIONS))],np.float32); gp=gp/gp.sum()
    mp={}; cnt=Counter()
    for s,yi in zip(train_samples,y_idx):
        k=key_for(s,kind)
        if k not in mp: mp[k]=np.ones(len(ACTIONS),np.float32)*smooth
        mp[k][yi]+=1; cnt[k]+=1
    lmp={k:np.log(v/v.sum()+1e-6).astype(np.float32) for k,v in mp.items() if cnt[k]>=min_count}
    return {'kind':kind,'global':np.log(gp+1e-6).astype(np.float32),'map':lmp}
def prior_scores(prior,eval_samples):
    out=np.zeros((len(eval_samples),len(ACTIONS)),np.float32); mp=prior['map']; glob=prior['global']; kind=prior['kind']
    for i,s in enumerate(eval_samples): out[i]=mp.get(key_for(s,kind),glob)
    return norm_scores(out)
def struct_features(samples):
    rows=[]
    for s in samples:
        meta=s.get('session_meta',{}) or {}; ws=meta.get('workspace',{}) or {}; users,acts,args,results=hist(s)
        ti=float(meta.get('turn_index',0) or 0); hist_len=len(s.get('history',[]) or []); ac=len(acts); last=acts[-1] if acts else 'NONE'; ci=str(ws.get('last_ci_status','')); dirty=1 if ws.get('git_dirty') else 0; openc=len(ws.get('open_files',[]) or [])
        kws=kw_tokens(s); rt=result_tags(results)
        row=[ti,hist_len,ac,float(meta.get('budget_tokens_remaining',0) or 0)/200000.0,float(meta.get('elapsed_session_sec',0) or 0)/1600.0,float(ws.get('loc',0) or 0)/90000.0,dirty,openc/5.0]
        for a in ['NONE']+ACTIONS: row.append(1.0 if last==a else 0.0)
        for a in ACTIONS: row.append(1.0 if any(x==a for x in acts[-3:]) else 0.0)
        for c in ['none','passed','failed']: row.append(1.0 if ci==c else 0.0)
        for k in ['kw_test','kw_lint','kw_web','kw_ask','kw_plan','kw_edit','kw_create','kw_search','kw_list','kw_read','kw_run','kw_none']: row.append(1.0 if k in kws else 0.0)
        for rtag in ['res_fail','res_pass','res_missing','res_empty','res_tests','res_lint','res_diff']: row.append(1.0 if rtag in rt else 0.0)
        # turn bucket one-hot
        for b in [1,2,3,4,5,6,8,10,12,99]: row.append(1.0 if (ti==b or (b==99 and ti>=13)) else 0.0)
        rows.append(row)
    return np.array(rows,dtype=np.float32)
def load_train():
    samples=[]
    with open('/mnt/data/train.jsonl',encoding='utf-8') as f:
        for line in f:
            if line.strip(): samples.append(json.loads(line))
    labs=pd.read_csv('/mnt/data/train_labels.csv')
    id_to_s={s['id']:s for s in samples}
    samples=[id_to_s[i] for i in labs['id'].values]
    y=np.array([A2I[a] for a in labs['action'].values],dtype=np.int16)
    groups=np.array([re.sub(r'-step_\d+$','',s['id']) for s in samples])
    return samples,y,groups

def make_model(spec):
    name,kind,typ=spec
    if typ=='svc04': return TfidfVectorizer(max_features=280000,min_df=1,ngram_range=(1,2),sublinear_tf=True), LinearSVC(C=0.4,class_weight='balanced',max_iter=4000)
    if typ=='svc08': return TfidfVectorizer(max_features=280000,min_df=1,ngram_range=(1,2),sublinear_tf=True), LinearSVC(C=0.8,class_weight='balanced',max_iter=4000)
    if typ=='svc06': return TfidfVectorizer(max_features=280000,min_df=1,ngram_range=(1,2),sublinear_tf=True), LinearSVC(C=0.6,class_weight='balanced',max_iter=4000)
    if typ=='prompt': return TfidfVectorizer(max_features=180000,min_df=1,ngram_range=(1,4),sublinear_tf=True), LinearSVC(C=0.8,class_weight='balanced',max_iter=4000)
    if typ=='char': return TfidfVectorizer(max_features=220000,min_df=2,analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True), LinearSVC(C=0.5,class_weight='balanced',max_iter=4000)
    if typ=='sgd': return TfidfVectorizer(max_features=280000,min_df=1,ngram_range=(1,2),sublinear_tf=True), SGDClassifier(loss='modified_huber',alpha=1e-5,class_weight='balanced',max_iter=60,random_state=7)
    if typ=='nb': return CountVectorizer(max_features=280000,min_df=1,ngram_range=(1,3)), ComplementNB(alpha=0.05)
    raise ValueError(typ)

def tune_bias(scores,y,base_bias=None,classes=None,span=0.8,steps=17,rounds=3):
    bias=np.zeros(scores.shape[1],dtype=np.float32) if base_bias is None else base_bias.astype(np.float32).copy()
    if classes is None: classes=list(range(scores.shape[1]))
    best=f1_score(y,(scores+bias).argmax(1),average='macro')
    for _ in range(rounds):
        improved=False
        for c in classes:
            cur=bias[c]; bestv=cur
            for d in np.linspace(-span,span,steps):
                bias[c]=cur+d
                f=f1_score(y,(scores+bias).argmax(1),average='macro')
                if f>best:
                    best=f; bestv=bias[c]; improved=True
            bias[c]=bestv
        span*=0.5
        if not improved: break
    return bias,best


# Compatibility patch for NumPy 2.x pickles loaded under NumPy 1.x
try:
    import numpy as _np
    if 'numpy._core' not in sys.modules: sys.modules['numpy._core'] = _np.core
    if 'numpy._core.numeric' not in sys.modules: sys.modules['numpy._core.numeric'] = _np.core.numeric
    if 'numpy._core.multiarray' not in sys.modules: sys.modules['numpy._core.multiarray'] = _np.core.multiarray
except Exception:
    pass

def load_test(path):
    arr=[]
    with open(path,encoding='utf-8') as f:
        for line in f:
            if line.strip(): arr.append(json.loads(line))
    return arr

def _v7_fallback_scores(base_dir, samples, meta_pack):
    """Original v7 meta path. Used if XGBoost is unavailable or fails."""
    parts=[]
    for entry in meta_pack['models']:
        with open(base_dir/entry['file'],'rb') as f: pack=pickle.load(f)
        texts=[BUILDERS[pack['kind']](ss) for ss in samples]
        X=pack['vectorizer'].transform(texts)
        parts.append(aligned_scores(pack['clf'],X,len(samples)))
    with open(base_dir/'model'/'priors.pkl','rb') as f: priors=pickle.load(f)
    for pr in priors:
        parts.append(prior_scores(pr,samples))
    Xmeta=np.hstack(parts+[struct_features(samples)]).astype(np.float32)
    meta=meta_pack['meta']
    if hasattr(meta,'decision_function'): z=meta.decision_function(Xmeta)
    else: z=meta.predict_proba(Xmeta)
    scores=np.zeros((len(samples),len(ACTIONS)),np.float32)
    for j,c in enumerate(meta.classes_): scores[:,int(c)]=z[:,j]
    bias=np.asarray(meta_pack.get('bias',[0.0]*len(ACTIONS)),dtype=np.float32)
    return scores,bias


def main():
    base_dir=Path(__file__).resolve().parent
    data_dir=base_dir/'data'; out_dir=base_dir/'output'; out_dir.mkdir(exist_ok=True)
    samples=load_test(data_dir/'test.jsonl')
    with open(base_dir/'model'/'meta.pkl','rb') as f: meta_pack=pickle.load(f)

    # v9 path: XGBoost is used as the final meta-classifier.
    # Feature layout: 8 base-model score blocks (112 dims)
    #              + 7 selected prior score blocks (98 dims)
    #              + 69 structural/session features = 279 dims.
    selected_prior_kinds={
        'kw_last_turn','kw_last2_turn','result_last','meta_last',
        'turn_only','last_ci_dirty','hist_kw_last'
    }
    try:
        parts=[]
        for entry in meta_pack['models']:
            with open(base_dir/entry['file'],'rb') as f: pack=pickle.load(f)
            texts=[BUILDERS[pack['kind']](ss) for ss in samples]
            X=pack['vectorizer'].transform(texts)
            parts.append(aligned_scores(pack['clf'],X,len(samples)))
        with open(base_dir/'model'/'priors.pkl','rb') as f: priors=pickle.load(f)
        for pr in priors:
            if pr.get('kind') in selected_prior_kinds:
                parts.append(prior_scores(pr,samples))
        Xmeta=np.hstack(parts+[struct_features(samples)]).astype(np.float32)
        if Xmeta.shape[1] != 279:
            raise RuntimeError(f'unexpected xgb meta feature dim: {Xmeta.shape[1]}')
        from xgboost import XGBClassifier
        xgb=XGBClassifier()
        xgb.load_model(str(base_dir/'model'/'xgb_meta_final.json'))
        proba=xgb.predict_proba(Xmeta).astype(np.float32)
        scores=np.log(proba+1e-6).astype(np.float32)
        bias=np.load(base_dir/'model'/'xgb_meta_bias.npy').astype(np.float32)
    except Exception as e:
        print('xgb meta fallback to v7:', repr(e), file=sys.stderr)
        scores,bias=_v7_fallback_scores(base_dir, samples, meta_pack)

    pred=(scores+bias).argmax(1)
    pd.DataFrame({'id':[s.get('id','') for s in samples],'action':[ACTIONS[int(i)] for i in pred]}).to_csv(out_dir/'submission.csv',index=False)
if __name__=='__main__': main()
