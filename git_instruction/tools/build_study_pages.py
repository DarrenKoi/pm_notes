# 공부용 페이지 4개 생성 (claude.ai Artifact 게시용): 단계별 폴더에 index.html(deck 보기, 절 목록, 장별 설명)과 읽기 전용 deck 사본
# python tools/build_study_pages.py  -> _study/<단계>/ 생성 (gitignore). 게시는 index.html + deck 사본을 files로
import html
import json
import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
OUT = SRC / "_study"
BLOCK = re.compile(r'(id="bento-doc">)(.*?)(</script>)', re.S)

LEVELS = {
    "beginner": ("Git 초급 학습", "혼자서 버전 관리하기", ["01-git-beginner"]),
    "intermediate": ("Git 중급 학습", "팀과 함께 쓰기", ["02-git-intermediate"]),
    "advanced": ("Git 고급 학습", "이력 관리와 자동화", ["03-git-advanced"]),
    "agents": ("에이전트와 Git", "코딩 에이전트에게 Git을 맡길 때의 기준, 프롬프트, skill", ["04-git-with-agents"]),
}


def plain(h):
    return html.unescape(re.sub(r"<[^>]+>", "", h.replace("<br>", " "))).replace("\xa0", " ").strip()


def readonly_copy(stem, dest):
    s = (SRC / f"{stem}.bento.html").read_text(encoding="utf-8")
    m = BLOCK.search(s)
    doc = json.loads(m.group(2))
    doc["readonly"] = True
    body = json.dumps(doc, ensure_ascii=False).replace("<", "\\u003c")
    dest.write_text(s[:m.start(2)] + body + s[m.end(2):], encoding="utf-8")
    # 목차: section 장 (id sec*) 의 번호, 제목, 설명
    secs = []
    for sl in doc["slides"]:
        if sl["id"].startswith("sec"):
            t = {e["id"]: plain(e["html"]) for e in sl["elements"] if e["type"] == "text"}
            secs.append((t.get("sec-num", ""), t.get("sec-title", ""), t.get("sec-desc", "")))
    notes = []
    for i, sl in enumerate(doc["slides"], 1):
        t = {e["id"]: plain(e["html"]) for e in sl["elements"] if e["type"] == "text"}
        name = t.get("title") or t.get("sec-title") or t.get("cover-title") or sl["id"]
        if sl["id"].startswith("sec"):
            name = f'{t.get("sec-num", "")} {name}'
        notes.append((i, name, sl.get("notes", "")))
    return doc["title"], len(doc["slides"]), secs, notes


PAGE = """<title>{title}</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>
/* 한 열: 머리말, deck 화면, 절 목록 */
:root {{ --bg:#ffffff; --fg:#262626; --sub:#595959; --line:#d6d9de; --mist:#f2f3f5; --accent:#0b3c8f;
  --sans:'Noto Sans KR','Malgun Gothic','Apple SD Gothic Neo',system-ui,sans-serif; --mono:'JetBrains Mono',Consolas,monospace; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#14171c; --fg:#e8eaed; --sub:#a8adb5; --line:#2e333b; --mist:#1d2128; --accent:#8fb4ff; color-scheme:dark }} }}
:root[data-theme="dark"] {{ --bg:#14171c; --fg:#e8eaed; --sub:#a8adb5; --line:#2e333b; --mist:#1d2128; --accent:#8fb4ff; color-scheme:dark }}
body {{ background:var(--bg); color:var(--fg); font-family:var(--sans); line-height:1.6; }}
.wrap {{ max-width:1100px; margin:0 auto; padding-block:28px 48px; padding-left:max(16px,env(safe-area-inset-left,0px)); padding-right:max(16px,env(safe-area-inset-right,0px)); display:grid; gap:28px; }}
.kicker {{ font:600 13px/1 var(--mono); letter-spacing:.12em; color:var(--accent); text-transform:uppercase; }}
h1 {{ font-size:clamp(26px,4vw,38px); margin:8px 0 6px; text-wrap:balance; }}
.lead {{ color:var(--sub); margin:0; max-width:65ch; }}
.deck {{ display:grid; gap:10px; }}
.deck h2 {{ font-size:20px; margin:0; }}
.frame {{ position:relative; width:100%; aspect-ratio:16/9; max-width:100%; border:1px solid var(--line); border-radius:8px; overflow:hidden; background:#fff; }}
.frame iframe {{ position:absolute; inset:0; width:100%; height:100%; border:0; }}
.row {{ display:flex; flex-wrap:wrap; gap:12px 20px; align-items:center; color:var(--sub); font-size:14px; }}
.row a {{ color:var(--accent); font-weight:600; }}
a:focus-visible {{ outline:2px solid var(--accent); outline-offset:2px; }}
ol.secs {{ list-style:none; padding:0; margin:0; display:grid; grid-template-columns:repeat(auto-fill,minmax(240px,1fr)); gap:10px; }}
ol.secs li {{ background:var(--mist); border-radius:8px; padding:12px 14px; display:grid; grid-template-columns:2.2em 1fr; gap:2px 8px; min-width:0; }}
ol.secs b {{ font:700 15px/1.4 var(--mono); color:var(--accent); grid-row:span 2; }}
ol.secs span {{ font-weight:700; }}
ol.secs small {{ color:var(--sub); font-size:13px; }}
details.notes {{ border:1px solid var(--line); border-radius:8px; padding:4px 16px; }}
details.notes summary {{ cursor:pointer; font-weight:700; padding:10px 0; color:var(--accent); }}
details.notes ol {{ list-style:none; padding:0; margin:0 0 12px; display:grid; gap:14px; }}
details.notes li {{ display:grid; grid-template-columns:2.4em 1fr; gap:8px; min-width:0; }}
details.notes li b {{ font:700 14px/1.6 var(--mono); color:var(--sub); font-variant-numeric:tabular-nums; }}
details.notes li span {{ font-weight:700; }}
details.notes li p {{ margin:2px 0 0; color:var(--fg); max-width:70ch; }}
.tips {{ color:var(--sub); font-size:14px; margin:0; padding-left:1.2em; }}
</style>
<div class="wrap">
  <header>
    <div class="kicker">Git, GitLab 기반</div>
    <h1>{title}</h1>
    <p class="lead">{sub}. 장을 넘기려면 화면을 한 번 누른 뒤 방향키를 쓰거나, 화면 아래 버튼을 누릅니다. 작은 화면에서는 새 창으로 크게 보기를 권합니다.</p>
  </header>
  {decks}
  <ul class="tips">
    <li>저장소 주소 gitlab.example.com 은 사내 GitLab 주소로 바꿔 읽습니다.</li>
  </ul>
</div>
"""

DECK = """<section class="deck">
    <h2>{dtitle}</h2>
    <div class="frame"><iframe src="{file}" title="{dtitle}" loading="lazy"></iframe></div>
    <div class="row"><span>{n}장</span><a href="{file}" target="_blank" rel="noopener">새 창으로 크게 보기</a></div>
    <ol class="secs">{secs}</ol>
    <details class="notes"><summary>장별 설명 보기 (발표자 노트)</summary><ol>{notes}</ol></details>
  </section>"""

for key, (title, sub, stems) in LEVELS.items():
    d = OUT / key
    d.mkdir(parents=True, exist_ok=True)
    parts = []
    for stem in stems:
        fname = f"{stem}.html"
        dtitle, n, secs, notes = readonly_copy(stem, d / fname)
        li = "".join(f"<li><b>{html.escape(a)}</b><span>{html.escape(b)}</span><small>{html.escape(c)}</small></li>" for a, b, c in secs)
        nl = "".join(f"<li><b>{i}</b><div><span>{html.escape(nm)}</span><p>{html.escape(tx)}</p></div></li>" for i, nm, tx in notes)
        parts.append(DECK.format(dtitle=html.escape(dtitle), file=fname, n=n, secs=li, notes=nl))
    (d / "index.html").write_text(PAGE.format(title=title, sub=sub, decks="\n  ".join(parts)), encoding="utf-8")
    print(d)
