from pathlib import Path
import json,hashlib,urllib.request,re,unicodedata,collections
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

def train_tw():
    root=Path('corpus');root.mkdir(exist_ok=True)
    def read(n,sha):
        p=root/n
        if not p.exists():
            url='https://huggingface.co/datasets/Riyuechang/PTT-Corpus-100K_Gossiping-1400-39400_v2/resolve/main/PTT_Corpus_board_38_count_20_greedy_mode_no_ai_max_50.json' if n=='ptt.json' else 'https://raw.githubusercontent.com/Larryveryhandsome/tw-scam-guard/HEAD/eval/'+n
            urllib.request.urlretrieve(url,p)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==sha.lower(),n+' has changed'
        return p.read_text(encoding='utf8')
    ptt=json.loads(read('ptt.json','FEADD4CEDC7F02B954670050306422893AC3AEB0548E2EC19EDBB2E6CAB7AB12'))
    gov=[json.loads(l) for l in read('real_gov.jsonl','C1DB5F658E4F6DA9FCAB11CD40B870ECE8454D985704EFCA367AF9490DD86A5F').splitlines()]
    dev=set(read('dev_real.txt','4192CED1EEB0C89290F8237F5434CD9E2B0547D301EFE63D94D582344F3CD0C7').split())
    test=set(read('test_real.txt','ADB83061DAE0C4C97C01CA244D51FA39023FC17E9A4DBF24DB7A7A21C90CA65B').split())
    assert not dev&test and dev|test=={r['id'] for r in gov}
    assert not {r['url'] for r in gov if r['id'] in dev}&{r['url'] for r in gov if r['id'] in test}
    rows=[]; seen=set()
    def norm(s):
        s=unicodedata.normalize('NFKC',s).lower()
        s=re.sub(r'https?://[^\s，。]+|www\.[^\s，。]+','網址',s)
        return re.sub('[^一-鿿a-z0-9]','',re.sub('[0-9]+','0',s))
    def put(s,group,train,w):
        key=norm(s)
        if key in seen or len(key)<2:return
        seen.add(key);rows.append([s,group,train,w])
    for r in gov:
        text=re.sub(r'[（(](?:釣魚|詐騙|假冒|惡意)[^）)]*[）)]','網址',r['text'])
        put(text,r['label'],r['id'] in dev,10)
    life=re.compile('早餐|午餐|晚餐|宵夜|便當|雞排|飲料|手搖|咖啡|泡麵|吃飯|好吃|夜市|火鍋|小吃|超商|全家|外送|超市|租屋|房租|下雨|天氣|颱風假|下班|上班|加班|通勤|上課|考試|同學|室友|朋友|家人|爸媽|女友|男友|同事|捷運|公車|高鐵|火車|騎車|機車|停車|開車|放假|過年|週末|假日|睡覺|旅遊|出國|運動|健身|打球|看電影|寵物|貓咪|狗狗|手機|洗衣|冷氣|房間|回家|便利商店')
    for r in ptt:
        q,a=r['question'],r['answer']
        if not life.search(q+a) or re.search('詐騙|詐欺|詐團|http|詐財|加LINE|@|[0-9]{6}',q+a,re.I):continue
        train=int(hashlib.sha256(r['article_id'].encode()).hexdigest(),16)%5!=0
        for s in (q,a):
            if 6<=len(s)<=55 and len(re.findall('[一-鿿]',s))>=5:put(s,'ptt',train,1)
    extra=json.loads(Path("sources_v4.json").read_text(encoding="utf8"))
    new=json.loads(Path("sources_v5.json").read_text(encoding="utf8"))
    extra+=new
    urls=lambda split:{r['url'].split('/')[-1] for r in extra if r['split']==split}
    assert not urls('train')&urls('test')
    for r in extra:
        g=r['label']
        assert norm(r['text']) not in seen
        put(r['text'],('fresh_' if r in new else 'extra_')+g,r['split']=='train',8 if g=='scam' else 25)
    for t in ['已收到您的信用卡款項，感謝您準時繳款','您的帳單已寄送至電子信箱','您本期信用卡費已自動扣繳成功','您尾號1234信用卡於今日消費500元','您的轉帳交易已完成，請勿回覆本簡訊','本筆交易驗證碼為000000，請勿提供給任何人','您訂購的商品已出貨，請至會員中心查詢訂單','您的訂單付款成功，感謝訂購','已收到您的訂單，商品將依序寄出','您的包裹已送達指定取件門市，請攜帶證件領取','訂單已取消，款項將退回原信用卡','您的貨件已由本人簽收','本區今日停水，請預先儲水','因設備維護暫停供電，敬請見諒','防災演習測試訊息，請勿驚慌','地震警報，請就近避難','老師提醒大家記得帶課本','提醒大家小心網路詐騙']:
        put(t,'authored',True,12)
    isrisk=lambda r:r[1] in ('scam','extra_scam','fresh_scam')
    print(collections.Counter((r[1],r[2]) for r in rows))
    data=[r for r in rows if r[2]]
    (root/"split.json").write_text(json.dumps(rows),encoding="utf8")
    vec=TfidfVectorizer(analyzer='char',ngram_range=(1,3),lowercase=False,max_features=40000,sublinear_tf=True)
    x=vec.fit_transform([norm(r[0]) for r in data])
    model=LinearSVC(C=2,random_state=42,class_weight={0:1,1:6}).fit(x,[int(isrisk(r)) for r in data],sample_weight=[r[3] for r in data])
    if '--cv' in __import__('sys').argv:
        import numpy as np
        from sklearn.model_selection import StratifiedKFold
        from sklearn.base import clone
        y=np.array([int(isrisk(r)) for r in data])
        z=np.empty(len(y))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=42).split(x,y):
            v=clone(vec)
            tr=v.fit_transform([norm(data[i][0]) for i in a])
            z[b]=clone(model).fit(tr,y[a],sample_weight=[data[i][3] for i in a]).decision_function(v.transform([norm(data[i][0]) for i in b]))
        for g in ['ptt','scam','legit']:print(g,np.percentile(z[[r[1]==g for r in data]],[0,10,25,50,90,99,100]))
    coef={k:[float(i),float(c)] for k,i,c in zip(vec.get_feature_names_out(),vec.idf_,model.coef_[0])}
    Path('tw_model.json').write_text(json.dumps([coef,float(model.intercept_[0])],ensure_ascii=False,separators=(',',':')),encoding='utf8')
    hold=[r for r in rows if not r[2]]
    margins=model.decision_function(vec.transform([norm(r[0]) for r in hold]))
    (root/'hold.json').write_text(json.dumps([[r[0],r[1],float(v)] for r,v in zip(hold,margins)]),encoding='utf8')
if __name__=='__main__':train_tw()

