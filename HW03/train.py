"""Run: python train.py. Download data, split by case, train and evaluate."""
from pathlib import Path
import json, zipfile, urllib.request, hashlib, re, unicodedata
import numpy as np
import pandas as pd
import joblib
from opencc import OpenCC
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
URL = 'https://huggingface.co/datasets/shergggggg/FGRC-SCD/resolve/main/FGRC-SCD-sms.zip'
MEMBER = 'message/finetuning_initial.json'
CC = OpenCC('t2s')

def normalize(text):
    text = CC.convert(unicodedata.normalize('NFKC', str(text))).lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' URL ', text)
    text = re.sub(r'\d+', ' NUM ', text)
    return re.sub(r'\s+', '', text)

def main():
    data_dir, out = ROOT / 'data', ROOT / 'outputs'
    data_dir.mkdir(exist_ok=True); out.mkdir(exist_ok=True)
    archive = data_dir / 'sms.zip'
    if not archive.exists():
        temp = archive.with_suffix('.part')
        urllib.request.urlretrieve(URL, temp)
        temp.replace(archive)
    with zipfile.ZipFile(archive) as z:
        df = pd.DataFrame(json.loads(z.read(MEMBER)))
    raw_count = len(df)
    df = df.dropna(subset=['文本', '风险类别', '案件编号']).copy()
    df['text'] = df['文本'].map(normalize)
    df['label'] = (df['风险类别'] != '无风险').astype(int)
    df = df[df.text.str.len() > 0].copy()
    conflicts = df.groupby('text').label.nunique()
    bad = set(conflicts[conflicts > 1].index)
    conflict_rows = int(df.text.isin(bad).sum())
    df = df[~df.text.isin(bad)].reset_index(drop=True)
    # Merge cases connected by identical normalized messages BEFORE deduplication.
    parent = list(range(len(df)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        parent[find(a)] = find(b)
    for col in ['案件编号', 'text']:
        seen = {}
        for i, value in enumerate(df[col]):
            if value in seen: union(i, seen[value])
            else: seen[value] = i
    df['group'] = [find(i) for i in range(len(df))]
    before_dedup = len(df)
    df = df.drop_duplicates('text').reset_index(drop=True)
    split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
    dev_i, test_i = next(split.split(df, groups=df.group))
    dev = df.iloc[dev_i]
    train_i, val_i = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=43).split(dev, groups=dev.group))
    parts = {'train':dev.iloc[train_i], 'validation':dev.iloc[val_i], 'test':df.iloc[test_i]}
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        assert set(parts[a].group).isdisjoint(parts[b].group)
        assert set(parts[a].text).isdisjoint(parts[b].text)
    for name, part in parts.items():
        if part.label.nunique() != 2: raise ValueError(f'{name} missing class')
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2,4), min_df=2, max_features=60000, sublinear_tf=True, dtype=np.float32)
    X = vectorizer.fit_transform(parts['train'].text)
    V = vectorizer.transform(parts['validation'].text)
    models = {'LogisticRegression':LogisticRegression(max_iter=1000, solver='liblinear', class_weight='balanced', random_state=42),
              'LinearSVC':LinearSVC(class_weight='balanced', random_state=42, max_iter=5000)}
    comparisons = []
    for name, model in models.items():
        print('Training', name, flush=True)
        model.fit(X, parts['train'].label)
        pred = model.predict(V)
        report = classification_report(parts['validation'].label,pred,output_dict=True,zero_division=0)
        comparisons.append({'model':name,'fraud_precision':report['1']['precision'],'fraud_recall':report['1']['recall'],'fraud_f1':report['1']['f1-score'],'macro_f1':report['macro avg']['f1-score']})
    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(out/'validation_comparison.csv',index=False)
    winner = comparison.sort_values('macro_f1',ascending=False).iloc[0]['model']
    # Test only the validation-selected model; do not tune against the test set.
    model = models[winner]
    test = parts['test'].copy()
    pred = model.predict(vectorizer.transform(test.text))
    report = classification_report(test.label,pred,output_dict=True,zero_division=0)
    cm = confusion_matrix(test.label,pred,labels=[0,1])
    joblib.dump({'vectorizer':vectorizer,'model':model,'name':winner},out/'model.joblib')
    test['prediction'] = pred
    test.loc[test.label != test.prediction, ['文本','风险类别','label','prediction']].to_csv(out/'errors.csv',index=False)
    manifest = pd.concat([p.assign(split=n) for n,p in parts.items()])
    manifest[['案件编号','group','split']].assign(text_sha256=manifest.text.map(lambda s:hashlib.sha256(s.encode()).hexdigest())).to_csv(out/'split_manifest.csv',index=False)
    summary = {'source_url':URL,'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'member':MEMBER,'raw_rows':raw_count,'conflicting_rows_removed':conflict_rows,'duplicate_rows_removed':before_dedup-len(df),'usable_rows':len(df),'groups':int(df.group.nunique()),'splits':{n:{'rows':len(p),'normal':int((p.label==0).sum()),'risk':int((p.label==1).sum())} for n,p in parts.items()},'selected_model':winner,'test_report':report,'confusion_matrix':cm.tolist(),'limitations':['Synthetic Simplified Chinese messages; not a Taiwan real-world benchmark.','Case IDs and exact normalized duplicates are grouped; other semantic near-duplicates can remain.','Dataset risk labels are mapped to binary; labels are not independently verified.','Model output is not a verified probability of real-world fraud.']}
    (out/'results.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(5,4)); ax.imshow(cm,cmap='Blues')
    for i in range(2):
        for j in range(2): ax.text(j,i,str(cm[i,j]),ha='center',va='center')
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Normal','Risk'],yticklabels=['Normal','Risk'],xlabel='Predicted',ylabel='Actual',title=f'{winner}: held-out test')
    fig.tight_layout(); fig.savefig(out/'confusion_matrix.png',dpi=160); plt.close(fig)
    print(comparison.to_string(index=False)); print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__ == '__main__': main()
