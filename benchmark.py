import torch,json,random,numpy as np
from pathlib import Path
from transformers import BertTokenizerFast,BertForSequenceClassification
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score
torch.manual_seed(42);random.seed(42);torch.set_num_threads(4)
rows=json.loads(Path('corpus/split.json').read_text())
train=[r for r in rows if r[2] and r[1]!='ptt']+random.sample([r for r in rows if r[2] and r[1]=='ptt'],400)
test=[r for r in rows if not r[2]]
def labels(data):return np.array([int(r[1].endswith('scam')) for r in data])
y=labels(train);truth=labels(test)
weights=np.array([1 if r[1]=='ptt' else 8 for r in train])
v=TfidfVectorizer(analyzer='char',ngram_range=(1,3),sublinear_tf=True)
sv=LinearSVC(C=2,random_state=42).fit(v.fit_transform([r[0] for r in train]),y,sample_weight=weights)
a=sv.decision_function(v.transform([r[0] for r in test]))
tok=BertTokenizerFast.from_pretrained('corpus/bert')
model=BertForSequenceClassification.from_pretrained('corpus/bert',use_safetensors=False)
opt=torch.optim.AdamW(model.parameters(),lr=4e-5)
def batch(samples):
 return tok([r[0] for r in samples],padding=True,truncation=True,max_length=96,return_tensors='pt')
model.train()
for epoch in range(5):
 ix=list(range(len(train)));random.shuffle(ix)
 for j in range(0,len(ix),16):
  ids=ix[j:j+16];opt.zero_grad()
  logits=model(**batch([train[i] for i in ids])).logits
  w=torch.tensor(weights[ids],dtype=torch.float)
  loss=(torch.nn.functional.cross_entropy(logits,torch.LongTensor(y[ids]),reduction='none')*w).sum()/w.sum()
  loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
 print('epoch',epoch+1,flush=True)
model.eval();model.save_pretrained('corpus/tuned');tok.save_pretrained('corpus/tuned')
b=np.zeros(len(test))
with torch.no_grad():
 ix=sorted(range(len(test)),key=lambda i:len(test[i][0]))
 for j in range(0,len(ix),32):
  ids=ix[j:j+32];z=model(**batch([test[i] for i in ids])).logits
  b[ids]=(z[:,1]-z[:,0]).numpy()
report={}
for name,s in [('LinearSVC',a),('CKIP_BERT_Tiny',b)]:
 report[name]={'AP':average_precision_score(truth,s)}
 for group in ['risk','ptt','normal_notice']:
  mask={'risk':truth==1,'ptt':np.array([r[1]=='ptt' for r in test]),'normal_notice':np.array([r[1]!='ptt' for r in test])&(truth==0)}[group]
  report[name][group]=[int((s[mask]>0).sum()),int(mask.sum())]
print(report)
Path('benchmark.json').write_text(json.dumps(report,indent=2))
