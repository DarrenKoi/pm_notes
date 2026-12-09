# -*- coding: utf-8 -*-
"""Bento deck 부품. 좌표와 색을 한 곳에 모아 세 deck이 같은 형태가 되게 한다.

git_instruction/tools/bento_kit.py 사본 (폴더 독립성). 색과 배치는 같은 장표 스타일: 흰 바탕, 검정 글자, 진한 파랑 하나,
주황은 주의와 ⟨확인⟩ 자리에만.
"""
import html as _html
import json
import math
import re
import subprocess
from pathlib import Path

SHELL_URL = "https://bento.page/releases/slides/Bento_Slides.bento.html"

INK = "#262626"
SUB = "#595959"
DARK = "#404040"
GRAY = "#BFBFBF"
LINE = "#D0D0D0"
SILVER = "#D9D9D9"
MIST = "#F2F2F2"
BLUE = "#0B3C8F"
BLUE_PALE = "#E8F0FA"
RED = "#D7263D"
ORANGE = "#F38B1F"
WHITE = "#FFFFFF"

F = "'Malgun Gothic', 'Apple SD Gothic Neo', 'Noto Sans KR', system-ui, sans-serif"
MONO = "Consolas, 'D2Coding', 'SF Mono', Menlo, monospace"

X0, W = 64, 1152          # 좌우 여백 64px (0.5 inch 기준을 1280 폭에 맞춤)
BODY_Y, BODY_B = 152, 672  # 본문 위, 아래 끝


# Bento 텍스트는 b, i, u, s, code, br 만 남기고 색 지정은 지운다 (2026-11-30 확인).
# 그래서 요약문 핵심 문구는 밑줄, ⟨확인⟩은 볼드로 강조한다. 색 강조가 필요하면 별도 상자를 쓴다.
def blue(s):
    return f"<u>{s}</u>"


def orange(s):
    return f"<b>{s}</b>"


def check(what):
    return orange(f"⟨확인: {what}⟩")


def code_html(src):
    """코드 문자열을 줄바꿈, 들여쓰기가 살아 있는 html로."""
    out = []
    for ln in src.strip("\n").split("\n"):
        esc = _html.escape(ln, quote=False)
        # 공백을 그대로 살림 (주석 정렬). $ 두 개가 한 줄에 있으면 Bento가 수식으로 그리므로 \$ 로 막음
        out.append(esc.replace(" ", "&nbsp;").replace("$", "\\$"))
    return "<br>".join(out)


class Slide:
    def __init__(self, sid, notes, transition="none"):
        self.sid, self.notes, self.transition = sid, notes, transition
        self.els, self.n, self.extra = [], 0, {}

    def _id(self, eid):
        if eid:
            return eid
        self.n += 1
        return f"{self.sid}-{self.n}"

    def add(self, el):
        self.els.append(el)
        return el

    def text(self, x, y, w, h, html, size=22, bold=False, color=INK, align="left",
             valign="top", lh=1.45, font=F, id=None, fx=None, role=None, ls=None, weight=None):
        h = max(h, math.ceil(size * lh) + 2)  # 한 줄도 안 들어가는 상자 방지
        el = {"id": self._id(id), "type": "text", "x": x, "y": y, "w": w, "h": h,
              "html": html, "fontSize": size, "fontFamily": font,
              "fontWeight": weight or (700 if bold else 400), "color": color,
              "align": align, "valign": valign, "lineHeight": lh, "rotation": 0, "opacity": 1}
        if fx:
            el["fx"] = fx
        if role:
            el["role"] = role
        if ls is not None:
            el["letterSpacing"] = ls
        _fit_warn(self.sid, el)
        return self.add(el)

    def rect(self, x, y, w, h, fill=MIST, stroke="none", sw=0, r=8, id=None, fx=None,
             dashed=False, opacity=1, link=None, shape="rect"):
        el = {"id": self._id(id), "type": "shape", "shape": shape, "x": x, "y": y, "w": w, "h": h,
              "fill": fill, "stroke": stroke, "strokeWidth": sw, "radius": r,
              "rotation": 0, "opacity": opacity}
        if dashed:
            el["strokeStyle"] = "dashed"
        if fx:
            el["fx"] = fx
        if link:
            el["link"] = link
        return self.add(el)

    def dot(self, cx, cy, d, fill=INK, stroke="none", sw=0, id=None, fx=None):
        return self.rect(cx - d / 2, cy - d / 2, d, d, fill, stroke, sw, 0, id, fx, shape="ellipse")

    def line(self, x1, y1, x2, y2, color=DARK, width=2, arrow=True, dashed=False,
             march=False, id=None, fx=None, start=None):
        L = math.hypot(x2 - x1, y2 - y1)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        h = max(width * 2, 4)
        el = {"id": self._id(id), "type": "shape", "shape": "line",
              "x": round(cx - L / 2, 1), "y": round(cy - h / 2, 1), "w": round(L, 1), "h": h,
              "fill": color, "stroke": color, "strokeWidth": width, "radius": 0,
              "rotation": round(math.degrees(math.atan2(y2 - y1, x2 - x1)), 2), "opacity": 1}
        if arrow:
            el["lineEnd"] = "arrow"
        if start:
            el["lineStart"] = start
        if dashed or march:
            el["strokeStyle"] = "dashed"
        if march:
            el["fx"] = {"loop": {"type": "dash-march", "distance": 18, "duration": 1.4}}
        elif fx:
            el["fx"] = fx
        return self.add(el)

    def code(self, x, y, w, h, src, size=19, id=None, fx=None, lh=1.5):
        self.rect(x, y, w, h, MIST, LINE, 1, 8, id=(id + "-bg") if id else None, fx=fx)
        return self.text(x + 20, y + 14, w - 40, h - 28, code_html(src), size, font=MONO,
                         lh=lh, id=id, fx=fx)

    def table(self, x, y, w, h, rows, cols, size=19, id=None, fx=None, bold_first=True, pad_y=10):
        trs = []
        for i, r in enumerate(rows):
            cells = []
            for j, c in enumerate(r):
                cell = c if isinstance(c, dict) else {"html": c}
                if i > 0 and j == 0 and bold_first:
                    cell.setdefault("bold", True)
                cells.append(cell)
            trs.append({"cells": cells})
        el = {"id": self._id(id), "type": "table", "x": x, "y": y, "w": w, "h": h,
              "rotation": 0, "opacity": 1, "header": True,
              "columns": [{"w": c} for c in cols], "rows": trs,
              "style": {"headerBg": SILVER, "headerColor": INK, "zebra": MIST,
                        "borderColor": LINE, "borderWidth": 1, "cellPadX": 14,
                        "cellPadY": pad_y, "fontSize": size, "color": INK, "radius": 6}}
        if fx:
            el["fx"] = fx
        return self.add(el)

    def page(self, title, summary=None):
        """제목 좌측 상단 볼드, 그 아래 요약문 한 줄 가운데 정렬."""
        self.text(X0, 32, W, 50, title, 34, True, id="title", role="title", lh=1.3)
        if summary:
            self.text(X0, 92, W, 40, summary, 24, True, align="center", id="summary",
                      role="subtitle", lh=1.4)

    def card(self, x, y, w, h, head, body, size=20, dark=False, id=None, fx=None, head_size=None):
        """머리줄이 있는 상자. dark=True 는 강조 상자 (검정 바탕 머리줄)."""
        hs = head_size or size + 1
        hh = int(hs * 1.45) + 20
        self.rect(x, y, w, h, WHITE, LINE, 1, 8, id=id, fx=fx)
        self.rect(x, y, w, hh, INK if dark else SILVER, "none", 0, 8,
                  id=(id + "-h") if id else None, fx=fx)
        self.text(x + 16, y + 10, w - 32, hh - 16, head, hs, True, WHITE if dark else INK,
                  id=(id + "-ht") if id else None, fx=fx, lh=1.35)
        self.text(x + 16, y + hh + 12, w - 32, h - hh - 20, body, size,
                  id=(id + "-bt") if id else None, fx=fx)

    def out(self):
        d = {"id": self.sid, "background": WHITE, "transition": self.transition,
             "notes": self.notes, "elements": self.els}
        d.update(self.extra)
        return d


# ---------- 공통 장표 ----------

def cover(sid, kicker, title, sub, notes):
    s = Slide(sid, notes)
    # 오른쪽 커밋 그래프 장식: 점선이 흐르며 이력이 이어지는 느낌
    s.line(720, 470, 1180, 470, GRAY, 3, False, march=True)
    s.line(820, 470, 900, 340, GRAY, 3, False, march=True)
    s.line(900, 340, 1080, 340, GRAY, 3, False, march=True)
    s.line(1080, 340, 1140, 470, GRAY, 3, False, march=True)
    for cx in (760, 820, 960, 1140):
        s.dot(cx, 470, 26, WHITE, INK, 4)
    for cx in (900, 990, 1080):
        s.dot(cx, 340, 26, WHITE, BLUE, 4)
    s.dot(1140, 470, 26, BLUE, "none", 0, id="cover-head",
          fx={"loop": {"type": "motion-path", "path": "M0,0 C10,-14 -10,-14 0,0", "duration": 3,
                       "delay": 0, "ease": "none"}})
    s.text(X0 + 32, 190, 640, 30, kicker, 18, True, BLUE, id="kicker", role="kicker", ls=2)
    s.text(X0 + 32, 230, 640, 170, title, 56, True, id="cover-title", role="title", lh=1.2,
           valign="bottom")
    s.rect(X0 + 32, 420, 240, 8, BLUE, r=4, id="cover-bar")
    s.text(X0 + 32, 448, 640, 100, sub, 22, color=SUB, id="cover-sub", role="subtitle")
    return s


def toc(sid, title, items, notes):
    """목차. 카드를 누르면 해당 절 표지로 이동."""
    s = Slide(sid, notes)
    s.page(title, "카드를 누르면 해당 절로 이동")
    n = len(items)
    rows = math.ceil(n / 2)
    gap = 16
    ch = min(112, (BODY_B - BODY_Y - 8 - gap * (rows - 1)) // rows)
    cw = (W - 32) // 2
    for i, (num, name, desc, target) in enumerate(items):
        col, row = i // rows, i % rows
        x, y = X0 + col * (cw + 32), BODY_Y + 8 + row * (ch + gap)
        s.rect(x, y, cw, ch, MIST, LINE, 1, 8, link=target)
        s.text(x + 20, y, 64, ch, num, 30, True, BLUE, valign="middle")
        s.text(x + 88, y + ch / 2 - 34, cw - 108, 32, name, 22, True, lh=1.3)
        s.text(x + 88, y + ch / 2 + 2, cw - 108, 30, desc, 17, color=SUB, lh=1.35)
    return s


def section(sid, num, title, desc, notes):
    s = Slide(sid, notes)
    s.text(X0 + 32, 200, 300, 140, num, 120, True, BLUE, id="sec-num", lh=1.0)
    s.text(X0 + 32, 360, 1000, 70, title, 46, True, id="sec-title", role="title", lh=1.25)
    s.text(X0 + 32, 444, 1000, 70, desc, 22, color=SUB, id="sec-desc", role="subtitle")
    s.line(X0 + 32, 560, 1184, 560, GRAY, 3, False, march=True, id="sec-line")
    for i, cx in enumerate((X0 + 52, 420, 760, 1100)):
        s.dot(cx, 560, 22, BLUE if i == 3 else WHITE, "none" if i == 3 else INK, 0 if i == 3 else 3,
              id=f"sec-dot{i}")
    return s


# ---------- 글자 넘침 경고 (실제 확인은 브라우저 validate) ----------

def _text_width(t, size):
    w = 0
    for ch in t:
        o = ord(ch)
        w += size * (1.0 if o >= 0x1100 else 0.58)
    return w


def _fit_warn(sid, el):
    raw = re.sub(r"<br\s*/?>", "\n", el["html"])
    raw = _html.unescape(re.sub(r"<[^>]+>", "", raw))
    lines = 0
    for seg in raw.split("\n"):
        lines += max(1, math.ceil(_text_width(seg, el["fontSize"]) / max(el["w"], 1)))
    need = lines * el["fontSize"] * el["lineHeight"]
    if need > el["h"] + 2:
        print(f"  [넘침 의심] {sid} {el['id']}: 필요 {need:.0f}px > 높이 {el['h']}px  {raw[:30]!r}")


# ---------- 파일 쓰기 ----------

# 사내 값 파일: 공개 저장소에 올리지 않는 값 (gitignore). 형식은 internal-values.example.json
VALUES = Path(__file__).with_name("internal-values.json")

BLOCK = re.compile(r'(<script type="application/bento\+json" id="bento-doc">)(.*?)(</script>)', re.S)


def write_deck(path, title, subject, slides):
    """deck 파일을 쓴다. tools/internal-values.json 이 있으면 사내 값을 넣은 *_사내용 사본도 쓴다 (gitignore)."""
    path = Path(path)
    doc = {"format": "bento/slides", "version": 1, "title": title,
           "size": {"width": 1280, "height": 720},
           "theme": {"background": WHITE, "color": INK, "accent": BLUE, "fontFamily": F},
           "meta": {"subject": subject, "keywords": "sllm, vlm, finetuning, lora, rag"},
           "slides": [s.out() for s in slides]}
    _write(path, doc, None)
    if VALUES.exists():
        vals = json.loads(VALUES.read_text(encoding="utf-8"))
        vals = {k: v for k, v in vals.items() if v and not k.startswith("_")}  # 빈 값은 ⟨확인⟩ 그대로 둠
        _write(path.with_name(path.name.replace(".bento.html", "_사내용.bento.html")), doc, vals)


def _write(path, doc, vals):
    doc = dict(doc)
    if path.exists():
        shell = path.read_text(encoding="utf-8")
    else:
        # curl 사용: Python 인증서 설정과 무관하게 받음 (Windows 10 이상에도 기본 포함)
        shell = subprocess.run(["curl", "-fsSL", SHELL_URL], capture_output=True, check=True).stdout.decode("utf-8")
    m = BLOCK.search(shell)
    assert m, "bento-doc 블록 없음"
    old = json.loads(m.group(2)) if m.group(2).strip() else {}
    if path.exists() and old.get("docId"):   # 이미 만든 deck이면 문서 identity 유지
        doc["docId"] = old["docId"]
    body = json.dumps(doc, ensure_ascii=False, indent=1)
    for key, val in (vals or {}).items():
        body = body.replace(key, json.dumps(val, ensure_ascii=False)[1:-1])
    for bad in ("—", "·"):
        assert bad not in body, f"금지 기호 {bad!r} 포함"
    body = body.replace("<", "\\u003c")
    path.write_text(shell[:m.start(2)] + body + shell[m.end(2):], encoding="utf-8")
    print(f"{path.name}: {len(doc['slides'])}장")
