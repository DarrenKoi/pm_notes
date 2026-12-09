# -*- coding: utf-8 -*-
"""deck 검사: headless Chrome으로 bento.validate() 결과와 장표 PNG를 만든다.

python check_deck.py <deck.bento.html> <출력 폴더> [장 번호 ...]
장 번호를 주지 않으면 validate 결과만 출력한다. Chrome 경로는 CHROME 환경변수로 바꿀 수 있다.
"""
import html
import json
import os
import re
import subprocess
import sys
from pathlib import Path

CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

VALIDATE = """<script>setTimeout(()=>{const v=window.bento.validate();const o=document.createElement('pre');o.id='probe';
o.textContent=JSON.stringify(v.findings.filter(f=>f.severity!=='info'));document.body.appendChild(o)},4000)</script>"""

BLOCK = re.compile(r'(id="bento-doc">)(.*?)(</script>)', re.S)


def only_slide(src, n):
    """문서 블록에서 n번째 장만 남긴 사본 (편집기 첫 화면에 그 장이 뜸)."""
    m = BLOCK.search(src)
    doc = json.loads(m.group(2))
    doc["slides"] = [doc["slides"][n]]
    body = json.dumps(doc, ensure_ascii=False).replace("<", "\\u003c")
    return src[:m.start(2)] + body + src[m.end(2):]


def inject(src, tag, out):
    i = src.rfind("</body>")
    out.write_text(src[:i] + tag + src[i:], encoding="utf-8")


def chrome(*args):
    return subprocess.run([CHROME, "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", *args],
                          capture_output=True, text=True, timeout=90).stdout


def main():
    deck, outdir, nums = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3:]
    outdir.mkdir(parents=True, exist_ok=True)
    src = deck.read_text(encoding="utf-8")
    if not nums:
        tmp = outdir / "validate.html"
        inject(src, VALIDATE, tmp)
        dom = chrome("--virtual-time-budget=8000", "--dump-dom", tmp.as_uri())
        m = re.search(r'<pre id="probe">(.*?)</pre>', dom, re.S)
        found = json.loads(html.unescape(m.group(1))) if m else None
        if found is None:
            print("validate 결과 없음")
        for f in found or []:
            print(f["severity"], f["code"], f.get("slide"), f.get("element"), f["message"][:110])
        print(f"경고 {len(found or [])}건")
        return
    for n in nums:
        tmp = outdir / f"shot{n}.html"
        tmp.write_text(only_slide(src, int(n)), encoding="utf-8")
        png = outdir / f"slide{int(n):02d}.png"
        chrome("--window-size=1600,1000", "--virtual-time-budget=9000", f"--screenshot={png}", tmp.as_uri())
        print(png)


if __name__ == "__main__":
    main()
