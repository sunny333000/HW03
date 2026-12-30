import csv,json,joblib,opencc
from pathlib import Path
def build(template):
    root=Path('HW03/outputs')
    pack=joblib.load(root/'model.joblib')
    v,m=pack['vectorizer'],pack['model']
    assert v.analyzer=='char' and v.sublinear_tf and v.norm=='l2'
    weights={w:[float(x),float(y)] for w,x,y in zip(v.get_feature_names_out(),v.idf_,m.coef_[0])}
    chars={}
    for line in (Path(opencc.__file__).parent/'dictionary/TSCharacters.txt').read_text(encoding='utf8').splitlines():
        if line.strip() and not line.startswith('#'):
            k,val,*_=line.split()
            chars[k]=val
    r=json.loads((root/'results.json').read_text(encoding='utf8'))
    table='<table><tr><th>驗證集</th><th>風險 F1</th><th>Macro F1</th></tr>'
    for row in csv.DictReader((root/'validation_comparison.csv').read_text(encoding='utf8').splitlines()):
        table+=f"<tr><td>{row['model']}</td><td>{float(row['fraud_f1']):.5f}</td><td>{float(row['macro_f1']):.5f}</td></tr>"
    cm=r['confusion_matrix']
    table+=f"""</table><p>以案件分組切分 FGRC-SCD 合成簡體中文簡訊，使用字元 2–4 gram TF-IDF。選出的 {r['selected_model']} 在 {r['splits']['test']['rows']:,} 筆測試資料中，將 {cm[0][1]} 筆一般訊息誤報為風險，漏判 {cm[1][0]} 筆風險訊息。</p><p>未以台灣真實簡訊驗證。離線版使用 OpenCC 單字繁簡對照，與訓練時的詞組轉換可能有差異。標色來自人工規則，並非模型判斷依據。</p>"""
    data=json.dumps([weights,float(m.intercept_[0]),chars],ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    return template.replace('TW_DATA',Path('tw_model.json').read_text(encoding='utf8')).replace('METRICS',table).replace('MODELNAME',r['selected_model']).replace('PAYLOAD',data)
