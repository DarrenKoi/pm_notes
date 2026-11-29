# -*- coding: utf-8 -*-
"""deck 안의 사내 확인 자리(⟨확인: ...⟩, gitlab.example.com)를 장 번호와 함께 출력한다.

python tools/list_checks.py                 # 폴더의 공개 deck 4개
python tools/list_checks.py 파일.bento.html  # 특정 파일 (사내용 사본도 가능)
python tools/list_checks.py --skeleton      # internal-values.json 뼈대(JSON) 출력
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLOCK = re.compile(r'id="bento-doc">(.*?)</script>', re.S)
MARK = re.compile(r"⟨확인: [^⟩]*⟩|gitlab\.example\.com")


def plain(html):
    return re.sub(r"<[^>]+>", "", html.replace("<br>", " / ")).replace("&nbsp;", " ")


def scan(path):
    doc = json.loads(BLOCK.search(path.read_text(encoding="utf-8")).group(1))
    for no, slide in enumerate(doc["slides"], 1):
        for el in slide["elements"]:
            texts = []
            if el["type"] == "text":
                texts.append(("", el["html"]))
            elif el["type"] == "table":
                for r, row in enumerate(el["rows"]):
                    for c, cell in enumerate(row["cells"]):
                        texts.append((f" 표 {r + 1}행 {c + 1}열", cell["html"]))
            for where, html in texts:
                for key in MARK.findall(html):
                    yield no, slide["id"], el["id"] + where, key, plain(html)


def main():
    args = sys.argv[1:]
    skeleton = "--skeleton" in args
    files = [Path(a) for a in args if not a.startswith("--")] or sorted(
        p for p in ROOT.glob("0?-git-*.bento.html") if "_사내용" not in p.name)
    keys = {}
    for f in files:
        if not skeleton:
            print(f"\n## {f.name}")
        for no, sid, eid, key, text in scan(f):
            keys.setdefault(key, "")
            if not skeleton:
                print(f"- {no}장 (slide {sid}, element {eid}): {key}\n    문장: {text[:120]}")
    if skeleton:
        print(json.dumps(keys, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
