from pathlib import Path
import urllib.request
root=Path("corpus/bert")
root.mkdir(exist_ok=True,parents=True)
for name in ['config.json','vocab.txt','pytorch_model.bin']:
 if not (root/name).exists():
  urllib.request.urlretrieve('https://huggingface.co/ckiplab/bert-tiny-chinese/resolve/ca5496ebfd1b6f7c95740b0a06ecbc43f3135a3b/'+name,root/name)
print((root/'config.json').read_text())
