# HW03 ｜ 訊息守門員

台灣繁體中文詐騙訊息辨識與誤報分析。輸入訊息後，網頁顯示風險判斷、規則標色與查證建議。操作影片中的購物訊息是待查證案例，聯絡帳號已遮蔽。模型無法驗證寄件者身分。

[直接操作訊息守門員](https://sunny333000.github.io/HW03/) · [展示影片 MP4](HW03_Demo.mp4) · [Colab 筆記本](https://colab.research.google.com/github/sunny333000/HW03/blob/main/HW03.ipynb)

## 執行方式

使用 HW03.ipynb 依序執行至第 6 節，下載產出的 SignalCheck.html。第 7 節為可選的 BERT 比較。首次訓練需要網路。大型資料與權重不納入版本控制。已在 Windows、Python 3.12 CPU 測試本機腳本，未在 Colab 驗證。

在儲存庫根目錄執行下列命令即可重建網頁。完成後雙擊 SignalCheck.html，輸入訊息不會上傳。

```sh
python -m pip install -r requirements.txt
python HW03/train.py
python train_tw.py
python build.py
```

選做模型比較，需先完成台灣模型訓練。預訓練權重由 CKIP 下載，微調模型儲存在 corpus/tuned。

```sh
python -m pip install torch==2.6.0 transformers==4.49.0
python get_bert.py
python benchmark.py
```

## 模型與資料

- [FGRC-SCD](https://huggingface.co/datasets/shergggggg/FGRC-SCD) 合成簡訊依案件與重複文字分組，清理後 60,248 筆。以驗證集 Macro F1 比較 Logistic Regression 和 LinearSVC。
- 台灣輔助模型使用 11,221 筆訓練資料與 2,774 筆留出資料。來源包括 [PTT 生活問答](https://huggingface.co/datasets/Riyuechang/PTT-Corpus-100K_Gossiping-1400-39400_v2)、[機關網頁引文](https://github.com/Larryveryhandsome/tw-scam-guard/tree/HEAD/eval)、公開通知、查核片段及自編例句。逐筆節錄與改寫來源見 sources_v4.json、sources_v5.json。PTT 並未逐筆核實。
- 本編輯資料取自「Cofacts 真的假的」訊息回報機器人與查證協作社群，採 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 授權提供。若欲補充資訊請訪問 [Cofacts LINE bot](https://line.me/ti/p/@cofacts)。只使用公開片段，未使用完整資料包。
- [CKIP BERT Tiny](https://huggingface.co/ckiplab/bert-tiny-chinese) 採 GPL-3.0。比較實驗使用相同的 499 筆訓練資料。44 則風險中，LinearSVC 抓到 19 則，BERT 抓到 28 則。兩者在 32 則一般通知均誤報 2 則，對 2,698 句 PTT 分別警示 2 與 16 句。詳見 benchmark.json。
- 網頁使用兩個 LinearSVC 加上規則，與上述對照實驗不同。tw_eval.json 是網頁版本回歸紀錄，曾依樣本調整規則。audit.json 為另取的八則小樣本，audit_results.json 每列依序為預期、TW 4.0 與 TW 5.0，1 表示警示。新版對四則補助風險皆警示，四則銀行通知仍誤報三則。

本專題使用生成式 AI 協助整理資料、撰寫程式與製作展示。展示影片不含真實聯絡方式。

