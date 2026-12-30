from pathlib import Path
from export_ui import build
page = build(Path('template.html').read_text(encoding='utf8'))
Path('SignalCheck.html').write_text(page, encoding='utf8')
