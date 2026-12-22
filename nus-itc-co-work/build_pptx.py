# -*- coding: utf-8 -*-
"""report.md 를 요약한 보고용 장표(report.pptx) 생성.  실행: python3 build_pptx.py  (필요: python-pptx)

장표 하나 = 함수 하나, 맨 아래 SLIDES 가 순서다. 내용은 여기에 직접 적혀 있어 report.md 를 고치면 같이 고친다
(FACTS 의 수치가 report.md 에서 사라지면 저장 전에 오류가 난다). 마지막 장의 링크 주소는 report.md 의 참고 자료에서
읽으므로, 거기에 자료를 더하거나 빼면 REFS 도 맞춘다. 장표에는 report.md 같은 파일 이름을 적지 않는다.

배치: 16:9, Windows PowerPoint, 맑은 고딕. 회사 마스터에 옮겨 쓰므로 제목 아래 선, footer, 쪽 번호는 그리지 않는다.
  제목 26pt → 요약문 20pt 한 줄(**중요 문구** 만 파랑) → 본문 1.55~6.95 inch
  컬럼은 박스 없이 【머리】 14pt + 검정 1pt 실선, ○ 12pt, - 11pt, 그림 글자와 출처 9pt
"""
import copy
import math
import re
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FONT = "맑은 고딕"
rgb = RGBColor.from_string
INK, SUB, DARK, GRAY, LINE = map(rgb, ("262626", "595959", "404040", "BFBFBF", "D0D0D0"))
SILVER, MIST, WHITE = map(rgb, ("D9D9D9", "F2F2F2", "FFFFFF"))
BLUE, BLUE_PALE = rgb("0B3C8F"), rgb("E8F0FA")  # 파랑: 요약문의 중요 문구, 그림 머리말 / 연한 파랑: 표 강조 행, 관심 범위 띠

I = Inches
W, H, M = Emu(12192000), Emu(6858000), I(0.5)
BODY_TOP, BODY_BOTTOM = I(1.55), I(6.95)
HEAD_H, GAP = I(0.32), I(0.6)
CW = round((W - 2 * M - GAP) / 2)
LX, RX = M, M + CW + GAP                        # 2 컬럼의 왼쪽 x
LV1, LV2, LV3, NOTE = 14, 12, 11, 9
C, R = PP_ALIGN.CENTER, PP_ALIGN.RIGHT
MID = MSO_ANCHOR.MIDDLE

prs = Presentation()
prs.slide_width, prs.slide_height = W, H
MARK = re.compile(r"(\*\*.+?\*\*|__.+?__)")


# ---------- 기본 도구 ----------
def runs_of(t):
    """'**볼드**', '__밑줄__' 표기를 (글자, 옵션) 조각으로 나눈다."""
    return [(p[2:-2], {"bold": True}) if p.startswith("**") else (p[2:-2], {"underline": True}) if p.startswith("__")
            else (p, {}) for p in MARK.split(t) if p]


def put(p, runs, size, color=INK, bold=False):
    """문단 p 에 조각을 넣는다. 밑줄은 단어에만 긋고 띄어쓰기 자리는 비운다."""
    for t, o in runs:
        for piece in re.split(r"( +)", t) if o.get("underline") else [t]:
            if piece:
                r = p.add_run()
                r.text, f = piece, r.font
                f.name, f.size, f.bold = FONT, Pt(size), o.get("bold", bold)
                f.underline = bool(o.get("underline")) and not piece.isspace()
                f.color.rgb = o.get("color", color)


def text(s, x, y, w, h, paras, size=LV2, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         spacing=1.15, gap=0.45):
    """paras: 문자열 또는 문단 목록. '○ ', '- ' 로 시작하는 문단은 글머리 기호(내어쓰기)가 되고 '- ' 는 11pt."""
    tb = s.shapes.add_textbox(*map(round, (x, y, w, h)))
    tf = tb.text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, para in enumerate([paras] if isinstance(paras, str) else paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment, p.line_spacing, sz = align, spacing, size
        mark = para[0] if isinstance(para, str) and para[:2] in ("○ ", "- ") else None
        if mark:
            para, lead = para[2:], 0.2 if mark == "○" else 0.36
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(I(lead)))
            pPr.set("indent", str(-I(0.2 if mark == "○" else 0.13)))
            sz = size if mark == "○" else LV3
        if i:
            p.space_before = Pt(size * (0.2 if mark == "-" else gap))
        if mark:  # 순서가 정해져 있음: lnSpc, spcBef 다음에 buFont, buChar
            pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": FONT}))
            pPr.append(pPr.makeelement(qn("a:buChar"), {"char": mark}))
        put(p, runs_of(para) if isinstance(para, str) else para, sz, color, bold)
    return tb


def plain(sh, fill, line=None, width=1):
    """채움과 선만 남긴다 (p:style 을 지워 테마의 그림자, 그라데이션을 물려받지 않게)."""
    st = sh._element.find(qn("p:style"))
    if st is not None:
        sh._element.remove(st)
    if fill is not None:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line is not None:
        sh.line.color.rgb, sh.line.width = line, Pt(width)
    else:
        sh.line.fill.background()
    return sh


def box(s, x, y, w, h, fill=MIST, line=None, shape=MSO_SHAPE.RECTANGLE):
    b = plain(s.shapes.add_shape(shape, *map(round, (x, y, w, h))), fill, line)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        b.adjustments[0] = 0.12
    return b


def seg(s, x0, y0, x1, y1, color=INK, width=1, dash=False):
    c = s.shapes.add_connector(1, *map(round, (x0, y0, x1, y1)))
    c._element.remove(c._element.find(qn("p:style")))
    c.line.color.rgb, c.line.width = color, Pt(width)
    if dash:
        c.line.dash_style = 4
    return c


# ---------- 장표 틀 ----------
def slide(title, msg):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    text(s, I(0.3), I(0.15), W - 2 * M, I(0.46), title, size=26, bold=True, anchor=MID).name = "Title"
    runs = [(t, {"color": BLUE} if o else {}) for t, o in runs_of(msg)]
    text(s, I(0.8), I(0.75), W - I(1.6), I(0.45), [runs], size=20, bold=True, align=C, anchor=MID)
    return s


def column(s, x, head, items, y=BODY_TOP, w=CW, h=I(3)):
    """Lv1 【머리】 + 컬럼 폭 검정 실선, 그 아래 ○, - 목록."""
    text(s, x, y, w, HEAD_H - I(0.04), "【" + head + "】", size=LV1, bold=True, align=C, anchor=MSO_ANCHOR.BOTTOM)
    seg(s, x, y + HEAD_H, x + w, y + HEAD_H)
    if items:
        text(s, x + I(0.08), y + HEAD_H + I(0.15), w - I(0.16), h - HEAD_H - I(0.15), items, gap=0.6)


def fig_title(s, x, y, t, w=CW - I(0.16)):
    text(s, x, y, w, I(0.2), t, size=NOTE, color=BLUE, bold=True)


def note_line(s, y, label, body):
    text(s, M, y, W - 2 * M, I(0.25), [[(label + "  ", {"bold": True, "color": BLUE})] + runs_of(body)], size=LV3)


def source(s, *lines, x=M, w=W - 2 * M):
    """본문 맨 아래 출처와 계산 조건 (9pt, 오른쪽 정렬, 인자 하나가 한 줄)."""
    h = I(0.18 * len(lines) + 0.02)
    text(s, x, BODY_BOTTOM - h, w, h, list(lines), size=NOTE, color=SUB, align=R, anchor=MSO_ANCHOR.BOTTOM, spacing=1.0, gap=0)


def table(s, rows, x, y, widths, size=LV2, row_h=0.45, strong=(), pad=0.12):
    """rows[0] 이 머리줄. 첫 칸 볼드, strong 에 적은 행 번호는 연한 파랑 + 볼드. 둘레는 검정 선."""
    fr = s.shapes.add_table(len(rows), len(rows[0]), round(x), round(y), sum(map(I, widths)), I(row_h) * len(rows))
    t = fr.table
    for j, wd in enumerate(widths):
        t.columns[j].width = I(wd)
    for i, row in enumerate(rows):
        t.rows[i].height = I(row_h)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = SILVER if i == 0 else BLUE_PALE if i in strong else MIST if i % 2 == 0 else WHITE
            c.margin_left = c.margin_right = I(pad)
            c.margin_top = c.margin_bottom = I(0.02)
            c.vertical_anchor = MID
            put(c.text_frame.paragraphs[0], runs_of(val), size, bold=i == 0 or j == 0 or i in strong)
    box(s, x, y, sum(map(I, widths)), I(row_h) * len(rows), fill=None, line=INK).fill.background()
    return t


# ---------- 그림 ----------
def fig_bars(s, x, y, rows, unit, name_w, rh=0.26):
    """가로 막대. rows = [(이름, 값, 막대 옆 글, 강조)], unit = 값 1 의 길이(inch)"""
    for k, (name, v, label, on) in enumerate(rows):
        yy = y + I(rh * k)
        text(s, x, yy, I(name_w), I(0.2), name, size=NOTE, bold=on, anchor=MID)
        if v:
            box(s, x + I(name_w), yy + I(0.01), I(unit * v), I(0.18), fill=INK if on else GRAY)
        text(s, x + I(name_w + unit * v + 0.08), yy, I(0.75), I(0.2), label, size=NOTE, bold=on, anchor=MID)


def fig_log(s, x, y, w, ticks, lo, hi, rows, name_w, bands=(), rh=0.3):
    """로그 눈금 가로 비교. ticks = [(값, 글)], rows = [(이름, 최소, 최대 또는 None, 옆 글, 강조)] 또는 묶음 머리 문자열,
    bands = [(최소, 최대, 글)] 는 세로 띠 (첫 번째는 연한 파랑, 나머지는 연회색)."""
    x0, pw = x + I(name_w), w - I(name_w)
    at = lambda v: x0 + pw * (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    top = y + I(0.24)
    bottom = top + I(rh) * len(rows)
    for k, (a, b, t) in enumerate(bands):
        box(s, at(a), top, at(b) - at(a), bottom - top, fill=MIST if k else BLUE_PALE)
        text(s, (at(a) + at(b)) / 2 - I(1.4), y, I(2.8), I(0.2), t, size=NOTE, color=SUB if k else BLUE, bold=True, align=C)
    for v, t in ticks:
        seg(s, at(v), top, at(v), bottom, color=LINE, width=0.5)
        text(s, at(v) - I(0.4), bottom + I(0.03), I(0.8), I(0.18), t, size=NOTE, color=SUB, align=C)
    for k, row in enumerate(rows):
        yy = top + I(rh * k)
        if isinstance(row, str):
            box(s, x, yy, w + I(0.05), I(rh), fill=WHITE)  # 묶음 머리 줄은 띠와 눈금선을 끊어 비운다
            text(s, x, yy, w, I(rh), row, size=NOTE, color=SUB, bold=True, anchor=MID)
            continue
        name, a, b, label, on = row
        text(s, x, yy, I(name_w - 0.1), I(rh), name, size=NOTE, bold=True, anchor=MID, spacing=0.95, gap=0)
        fill, end = INK if on else GRAY, at(b or a)
        if b:
            box(s, at(a), yy + I(rh / 2 - 0.08), end - at(a), I(0.16), fill=fill)
        else:
            end += I(0.08)
            box(s, at(a) - I(0.08), yy + I(rh / 2 - 0.08), I(0.16), I(0.16), fill=WHITE if "미만" in label else fill, line=fill, shape=MSO_SHAPE.OVAL)
        left = end + I(0.09 * len(label) + 0.1) > x + w  # 오른쪽에 자리가 없으면 왼쪽에 적는다
        text(s, at(a) - I(2.66) if left else end + I(0.07), yy, I(2.5) if left else min(I(2.5), W - end - I(0.1)), I(rh), label, size=NOTE, bold=on,
             align=R if left else PP_ALIGN.LEFT, anchor=MID)


def fig_void(s, x, y, w, h):
    """void 깊이(가로)와 구분 가능한 void 지름(세로). 둘 다 로그 눈금, 지름 = 깊이의 1배(신호 1%)와 0.2배(0.01%)."""
    x0, x1, y0, y1 = x + I(0.62), x + w - I(1.5), y + I(0.25), y + h - I(0.42)
    ax = lambda z: x0 + (x1 - x0) * math.log10(z) / 3              # 1 µm ~ 1 mm
    ay = lambda d: y1 - (y1 - y0) * (math.log10(d) + 2) / 5        # 10 nm ~ 1 mm
    fig_title(s, x, y, "세로: 구분 가능한 가장 작은 void 지름, 가로: void 깊이 (로그 눈금)", w)
    for v, t in ((.01, "10 nm"), (.1, "100 nm"), (1, "1 µm"), (10, "10 µm"), (100, "100 µm"), (1000, "1 mm")):
        seg(s, x0, ay(v), x1, ay(v), color=LINE, width=0.5)
        text(s, x, ay(v) - I(0.1), I(0.55), I(0.2), t, size=NOTE, color=SUB, align=R, anchor=MID)
        if v >= 1:
            text(s, ax(v) - I(0.4), y1 + I(0.05), I(0.8), I(0.2), t, size=NOTE, color=SUB, align=C)
    box(s, x0, ay(.02), x1 - x0, ay(.01) - ay(.02), fill=MIST)
    text(s, x1 + I(0.08), ay(.0141) - I(0.17), I(1.45), I(0.34), ["10~20 nm", "영역"], size=NOTE, color=SUB,
         bold=True, anchor=MID, spacing=1.0, gap=0)
    for k, dash, lab, off in ((1, False, ["신호 1% 구분 가정", "(배경 불균일)"], 0.0), (.2, True, ["신호 0.01% 구분 가정", "(이상적 조건)"], 0.14)):
        seg(s, ax(1), ay(k), ax(1000), ay(k * 1000), width=1.75, dash=dash)
        text(s, x1 + I(0.08), ay(k * 1000) - I(0.17) + I(off), I(1.45), I(0.34),
             [[(lab[0], {"bold": True})], [(lab[1], {"color": SUB})]], size=NOTE, anchor=MID, spacing=1.0, gap=0)
        for z in (1, 50):
            d = k * z
            box(s, ax(z) - I(0.05), ay(d) - I(0.05), I(0.1), I(0.1), fill=INK, shape=MSO_SHAPE.OVAL)
            up = k == 1 and z > 1
            text(s, ax(z) + (I(-1.08) if up else I(0.08)), ay(d) + (I(-0.24) if up else I(0.05)), I(1), I(0.18),
                 f"{d:g} µm", size=NOTE, bold=True, align=R if up else PP_ALIGN.LEFT)
    sx, sy = ax(775), ay(40)
    box(s, sx - I(0.07), sy - I(0.07), I(0.14), I(0.14), fill=WHITE, line=INK, shape=MSO_SHAPE.DIAMOND)
    text(s, x1 + I(0.08), sy + I(0.02), I(1.45), I(0.34), [[("초음파(SAM) 40 µm", {"bold": True})], [("775 µm 실리콘 아래", {"color": SUB})]],
         size=NOTE, spacing=1.0, gap=0)


def fig_depth(s, x, y, w, h):
    """가열 주파수별 열 침투 깊이: 칩 14장(700 µm) 단면 위에 반타원 3개."""
    x0, top, sw = x + I(0.1), y + I(0.62), w - I(1.0)
    lh = (y + h - top) / 14
    for i in range(14):
        box(s, x0, top + lh * i, sw, lh, fill=MIST if i % 2 else WHITE, line=LINE)
    for frac, depth, f in ((.13, 50, "약 12 kHz"), (.40, 200, "약 700 Hz"), (.76, 700, "약 60 Hz")):
        cx, ry = x0 + sw * frac, lh * depth / 50
        rx = I(0.16) + ry * 0.55
        pts = [(cx + rx * math.cos(a), top + ry * math.sin(a)) for a in (math.pi * k / 40 for k in range(41))]
        fb = s.shapes.build_freeform(round(pts[0][0]), round(pts[0][1]))
        fb.add_line_segments([(round(a), round(b)) for a, b in pts[1:]], close=True)
        plain(fb.convert_to_shape(), BLUE_PALE, BLUE)
        box(s, cx - I(0.14), top - I(0.1), I(0.28), I(0.1), fill=INK)
        text(s, cx - I(0.8), top - I(0.47), I(1.6), I(0.34), [[(f, {"bold": True})], [(f"깊이 약 {depth} µm", {"color": SUB})]],
             size=NOTE, align=C, spacing=1.0, gap=0)
    text(s, x0 + sw + I(0.08), top, I(0.8), I(0.2), "가열, 측정면", size=NOTE, color=SUB, spacing=1.0)
    text(s, x0 + sw + I(0.08), y + h - I(0.2), I(0.8), I(0.2), "700 µm", size=NOTE, color=SUB, anchor=MSO_ANCHOR.BOTTOM)


# ---------- 장표 ----------
def s_cover():
    s = prs.slides.add_slide(prs.slide_layouts[6])
    text(s, I(1), I(2.95), W - I(2), I(0.8), "NUS Shin Sunmi 교수팀 MI 협력 검토", size=40, bold=True, align=C).name = "Title"
    text(s, I(1), I(3.85), W - I(2), I(0.5), "Thermal Measurement 기술의 반도체 MI (계측 & 검사) 활용 가능성", size=18, color=SUB, align=C)


def s_result():
    s = slide("협력 검토 결과", "**절연막 시편의 열물성 비교**부터 시작, **HBM 접합층**은 측정법 확인 후 검증")
    table(s, [("협력 주제", "판단", "근거"),
              ("절연막 열물성 계측 (시험 시편, offline)", "가능성 높음", "100 nm SiO₂ 리본 실적. 기판 위 막은 타 연구팀 사례, 상용 장비 대비 이점 확인 필요"),
              ("HBM 접합층 열저항 계측 (offline)", "사전 검토", "타 연구팀이 hybrid bonding 층을 레이저 방식으로 측정. 교수팀의 계면, 접합층 실적 미확인"),
              ("적층 칩 접합 결함 선별 (칩 단위)", "사전 검토", "교수 창업 기업 히트메트릭엑스의 첫 제품 목표와 일치. 검출 크기와 속도 미공개"),
              ("적층 칩 열전도 지도, 공정 중 웨이퍼 온도", "사전 검토", "마이크로 히터와 센서 제작 기술 보유. 열전도 지도 실적 없음, 센서 웨이퍼는 상용화"),
              ("EUV pellicle 방사율 측정", "사전 검토", "100 nm 리본의 열복사 측정 실적과 유사한 구조. 600 ℃ 이상에서의 측정 가능 여부 미확인"),
              ("막 두께, 선폭 등 치수(dimension) 계측", "우선순위 낮음", "두께는 간접 측정으로 기존 장비 대비 불리. 선폭 측정 사례 미확인"),
              ("피코초 초음파 매몰 구조 계측", "우선순위 낮음", "공동 저자로 참여한 분석 연구. 상용 장비 존재"),
              ("깊은 층, 층간 결함의 웨이퍼 전수 검사", "부적합", "깊을수록 작은 결함 구분 불가. 웨이퍼 한 장 79시간 (센서 1개, 50 µm 간격, 점당 10 ms)"),
              ("10~20 nm pattern 결함 검사", "부적합", "시편 평균 측정으로 위치 구분 불가. 15 nm void의 추정 신호는 측정 하한의 1/180 이하")],
          M, BODY_TOP, (3.75, 1.5, 7.08), row_h=0.41, strong=(1,))
    note_line(s, I(5.78), "다음 단계", "사내 수요 부서 확인 후 비기밀 시편 3~5종으로 **정답을 가린 검증(blind)** (수요 부서는 자사 담당팀 확인 필요)")
    note_line(s, I(6.12), "조사 범위", "공개 논문, 홈페이지, 대표 인터뷰 (2026-12-22 기준). 유료 논문은 초록까지 확인, 장비 수치는 제조사 사양")
    source(s, f"주요 MI 후보: {SLIDES.index(s_fields) + 1}장. SiO₂ 리본의 뜻: {SLIDES.index(s_ribbon) + 1}장. 참고 자료 {sum(len(g) for _, g in REFS)}건과 원문 링크: {SLIDES.index(s_refs) + 1}장")


def s_fields():
    s = slide("MI 적용 분야별 가능성", "**박막 시편의 품질 비교**가 1순위, **접합층 열저항과 접합 결함 선별**은 검증 후 판단")
    rh = 0.385
    t = table(s, [("구분", "분야", "판단", "열로 얻는 정보", "교수팀, 회사 기술과의 접점", "기존 기술과 비교"),
                  ("계측", "**박막 품질 비교 (시험 시편)**", "가능성 높음", "공정, 기공에 따른 열전도도 변화 (두께는 별도 측정)", "SiO₂ 리본, Cu 박막 측정 실적 (기판 위 절연막은 미확인)", "상용 열반사 장비 있음. 기공은 X선 반사율, 타원 기공 측정으로도 분석"),
                  ("", "**접합층, 계면의 열저항**", "사전 검토", "재료, 공정 조건별 열저항 비교", "계면과 접합층 측정 실적 미확인", "타 기관이 접합 시편을 레이저로 측정"),
                  ("", "**적층 칩의 열전도 지도**", "사전 검토", "TSV, 접합층의 자리별 열전도", "마이크로 히터와 센서 제작 (지도 실적 없음)", "타 기관 분해능 약 1.7 µm, 칩을 갈아내고 측정"),
                  ("", "**공정 중 웨이퍼 온도**", "사전 검토", "식각, 접합 공정의 온도 분포", "회사의 in-situ 온도 모니터링 계획", "식각용 센서 웨이퍼 상용화 (0.2 ℃ 이내)"),
                  ("", "**막 두께, 선폭 등 치수**", "우선순위 낮음", "두께는 열 모델로 간접 추정", "선폭 측정 사례 미확인", "타원계측, OCD가 유리"),
                  ("", "**이온 주입, anneal 모니터링**", "우선순위 낮음", "표면 근처의 손상과 열처리 변화", "실적 없음", "열파 방식 inline 장비를 양산에 사용"),
                  ("검사", "**접합 결함 선별 (칩 단위)**", "사전 검토", "void, 박리 (약한 접합은 추가 확인)", "히트메트릭엑스의 첫 제품 목표 (성능 미공개)", "초음파 약 10 µm, 새 장비 1 µm (Onto 발표)"),
                  ("", "**깊은 층 결함의 웨이퍼 전수 검사**", "부적합", "깊을수록 작은 결함 구분 불가", "웨이퍼 단위 측정 실적 미확인", "센서 1개로 약 79시간, 초음파 10~40분"),
                  ("", "**10~20 nm pattern 결함**", "부적합", "시편 평균값으로 위치 구분 불가", "최근 4년 38편 중 결함 검사 0편", "E-beam 10 nm 미만 감도 보고"),
                  ("불량 분석", "**short, leak 위치 확인**", "우선순위 낮음", "전기를 걸었을 때 발열 지점과 깊이", "신호 해석은 유사, 불량 분석 실적 미확인", "lock-in thermography 상용화"),
                  ("", "**동작 중인 소자의 발열 분포**", "우선순위 낮음", "전류별 발열과 접점의 열 차이", "탐침 열현미경(SThM) 실적 미확인", "타 기관 SThM 측정 사례 (연구 단계)")],
              M, BODY_TOP, (0.9, 2.5, 1.1, 2.45, 2.7, 2.68), size=10, row_h=rh, strong=(1,), pad=0.07)
    for a, b in ((1, 6), (7, 9), (10, 11)):  # 계측, 검사, 불량 분석 칸 합치기
        t.cell(a, 0).merge(t.cell(b, 0))
        t.cell(a, 0).fill.fore_color.rgb = WHITE
        if a > 1:
            seg(s, M, BODY_TOP + I(rh * a), W - M, BODY_TOP + I(rh * a))
    note_line(s, I(6.3), "1순위 이유", f"교수팀 실적과 가깝고 시험 시편으로 바로 확인 가능. __상용 장비보다 낫다는 근거는 없어__ 이점 확인 필요 ({SLIDES.index(s_ask) + 1}장 질문)")
    source(s, "판단은 협력 우선순위 기준 (양산 적합성은 별도 평가). 79시간은 50 µm 간격, 점당 10 ms 가정. 사례: Guo 외 (2026), Chen 외 (2026), Zandavi 외 (2024), Menges 외 (2016), Bonam 외 (2014)",
           "기존 장비: Onto Innovation (2025), Nova, KLA-Tencor (식각용 센서 웨이퍼), KLA-Tencor (2007, 이온 주입 계측), Thermo Fisher, Laser Thermal (박막 열반사). 기공 분석: Lin 외 (2000)")


def s_team():
    s = slide("교수팀 연구 분야", "최근 4년 논문 38편 중 **웨이퍼 결함 검사 0편**, 접점은 **나노 시편과 박막의 열 측정**")
    column(s, LX, "교수팀 개요", [
        "○ **소속**: NUS 기계공학과 조교수, HEAT Lab 운영",
        "○ **경력**: UC San Diego 재료공학 박사 (2019), 한양대 화학공학 학사와 석사",
        "○ **팀 구성**: 연구원 2명, 박사과정 4명, 석사과정 1명, 방문 박사과정 3명",
        "○ **창업**: 히트메트릭엑스 (2025-09, 대전) 대표이사 겸임",
        "○ **반도체 과제**: NUS와 TSMC 공동 과제 참여 (2024-05 시작, 웨이퍼 테스트용 열전 냉각). 결함 검사와 무관, 현재 진행 여부 미확인"])
    fig_title(s, LX + I(0.08), I(4.4), "MI와 관련 있는 최근 측정 실적 (최근 순)")
    table(s, [("연도", "측정 대상", "결과"),
              ("2026", "단일층 h-BN/SiO₂ 이중층", "h-BN 한 층 추가로 방사율 3.4배 증가"),
              ("2025", "F₁₆CuPc 나노리본 1개", "열전도도 약 0.3 W/mK"),
              ("2023", "Cu 박막 300 nm", "면 방향 열전도도 346 W/mK"),
              ("2023", "Ge₂Sb₂Te₅/SiO₂ 나노리본", "열복사와 열전도 분리, 열복사 3.5배 증가")],
          LX + I(0.08), I(4.64), (0.6, 2.2, 2.9), size=NOTE, row_h=0.37, pad=0.08)
    column(s, RX, "최근 4년 논문 주제 (38편)", None)
    fig_bars(s, RX + I(0.08), I(2.08), [
        ("열전 소재와 소자", 9, "9편", False), ("나노 시편, 박막, 계면 열전도", 6, "6편", True),
        ("초고속 분광 (공동 저자 중심)", 6, "6편", True), ("포논 폴라리톤, 열복사", 5, "5편", True),
        ("방열, 단열 복합재", 5, "5편", False), ("건축 단열, 냉각 에너지", 4, "4편", False), ("기타", 3, "3편", False),
        ("웨이퍼 결함 검사", 0, "0편", True)], unit=0.33, name_w=2.05, rh=0.33)
    box(s, RX + I(0.08), I(4.79), I(0.13), I(0.13), fill=INK)
    text(s, RX + I(0.27), I(4.755), I(2.6), I(0.2), "측정, 분석 기술이 MI와 관련된 주제", size=NOTE, color=SUB, anchor=MID)
    box(s, RX + I(3.0), I(4.79), I(0.13), I(0.13), fill=GRAY)
    text(s, RX + I(3.19), I(4.755), I(2.4), I(0.2), "MI와 거리가 먼 주제", size=NOTE, color=SUB, anchor=MID)
    text(s, RX + I(0.08), I(5.15), CW - I(0.16), I(1.3), [
        "○ **MI 접점**: 나노 시편, 박막, 계면의 열전도 측정과 초고속 분광 해석",
        "○ **한계**: 조사 범위에서 웨이퍼 단위 측정과 결함 검출 __실적 미확인__"], gap=0.6)
    source(s, "출처: HEAT Lab 홈페이지, OpenAlex (2022-12-22 이후 논문, 주제는 직접 분류)")


def s_device():
    s = slide("핵심 기술: 시편을 띄워 재는 열측정 소자", "온도 분해능 **약 0.1 mK**, 결함 위치가 아닌 **시편 전체의 평균 열전도** 측정")
    column(s, LX, "측정 방식과 성능", [
        "○ **측정 방식** (suspended device): 시편을 띄워 한쪽 가열, 반대쪽 온도 측정",
        "- 나노 시편 하나를 지나는 열을 분리 측정",
        "○ **강점**: 온도와 열 컨덕턴스 분해능",
        "○ **한계**: __시편 내 위치 구분 불가__",
        "- 진공에서 기판과 분리한 소자의 값으로, 웨이퍼 접촉 시 성능은 별도 확인 필요",
        "- NUS 제작 소자의 분해능은 초록에 없어 직접 확인 필요"])
    fig_title(s, LX + I(0.08), I(4.3), "측정 하한과 시편 크기")
    table(s, [("지표", "교수의 2019년 소자", "비교 대상"),
              ("온도", "약 0.1 mK (0.0001 ℃)", "주사 열현미경(SThM) 약 15 mK (0.015 ℃)"),
              ("열 컨덕턴스", "약 0.25 pW/K", "NUS 2024년 시편 1.63 nW/K (약 6,500배)"),
              ("시편 크기", "폭 6~12 µm, 길이 50~600 µm", "위치 분해능이 아님 (SThM은 약 10 nm)")],
          LX + I(0.08), I(4.54), (0.95, 1.95, 2.8), size=NOTE, row_h=0.48, pad=0.08)
    column(s, RX, "소자 구조와 SEM 사진", None)
    iw = CW - I(0.16)
    s.shapes.add_picture(str(HERE / "figures/shin-2019-suspended-device.png"), RX + I(0.08), I(2.05), width=iw)._element.nvPicPr.cNvPr.set(
        "descr", "시편을 띄워 재는 열측정 소자의 구조와 SEM 사진. 두께 100 nm SiO2 리본 측정")
    text(s, RX + I(0.08), I(5.95), iw, I(0.55), [
        "구조(a)와 SEM 사진(b~f, 눈금 30 µm). 두께 100 nm SiO₂ 리본, UC San Diego 시절 연구",
        "Shin 외, Nature Communications 10, 1377 (2019), CC BY 4.0, 원본 그대로 사용"], size=NOTE, color=SUB, gap=0.2)
    source(s, "mK, 열 컨덕턴스의 뜻: 별첨 측정 용어. 비교값: Li 외 (2024), Zheng 외 (2013), Kim 외 (2012)")


def s_ribbon():
    s = slide("별첨: 측정 용어 (SiO₂ 리본, 절연막과 계면)", "SiO₂ 리본은 **기판에서 띄운 산화막 띠**, **계면이 아닌 막 자체**의 열물성 측정")
    column(s, LX, "SiO₂ 리본 측정", [
        "○ **뜻**: 얇고 긴 띠 모양으로 만들어 기판에서 띄운 SiO₂ 산화막",
        "- 두께 100 nm, 폭 6~12 µm, 길이 50~600 µm",
        "○ **띄우는 이유**: 기판에 붙어 있으면 __열이 대부분 기판으로 이동__",
        "○ **측정 방법**: 진공에서 한쪽 끝을 가열하고 양 끝의 온도 상승을 비교",
        "- 짧은 리본에서는 열전도도, 긴 리본에서는 열복사로 나가는 열 확인"])
    fx, fw = LX + I(0.08), I(2.65)
    fig_title(s, fx, I(4.05), "옆에서 본 모습 (단순화한 그림, 비율은 실제와 다름)")
    top, base = I(4.95), I(5.85)                 # 막의 윗면, 기판의 바닥
    for k, (x, name, cap) in enumerate(((fx, "기판 위의 막", "열이 기판으로 이동해 막만의 값 분리 어려움"),
                                        (LX + CW - I(0.08) - fw, "기판에서 띄운 리본", "열이 띠를 따라 이동해 띠 하나만 측정"))):
        text(s, x, I(4.36), fw, I(0.2), name, size=NOTE, bold=True, align=C)
        if k == 0:
            box(s, x, top + I(0.08), fw, base - top - I(0.08), fill=SILVER)
            for j in range(5):
                box(s, x + fw * (j + 0.5) / 5 - I(0.08), top + I(0.16), I(0.16), I(0.34 - 0.04 * j), fill=BLUE, shape=MSO_SHAPE.DOWN_ARROW)
        else:
            box(s, x, base - I(0.22), fw, I(0.22), fill=SILVER)
            for px in (x, x + fw - I(0.45)):
                box(s, px, top + I(0.08), I(0.45), base - top - I(0.3), fill=SILVER)
            box(s, x + I(0.6), top + I(0.2), fw - I(1.2), I(0.14), fill=BLUE, shape=MSO_SHAPE.RIGHT_ARROW)
            text(s, x + I(0.5), top + I(0.4), fw - I(1), I(0.2), "빈 공간 (진공)", size=NOTE, color=SUB, align=C, anchor=MID)
            box(s, x + fw - I(0.4), top - I(0.24), I(0.4), I(0.24), fill=MIST, line=INK)
            text(s, x + fw - I(0.4), top - I(0.24), I(0.4), I(0.24), "측정", size=NOTE, bold=True, align=C, anchor=MID)
        box(s, x, top, fw, I(0.08), fill=INK)
        text(s, x + I(0.5), top - I(0.24), fw - I(1), I(0.2), "SiO₂ 100 nm", size=NOTE, align=C, anchor=MID)
        box(s, x, top - I(0.24), I(0.4), I(0.24), fill=INK)
        text(s, x, top - I(0.24), I(0.4), I(0.24), "가열", size=NOTE, bold=True, color=WHITE, align=C, anchor=MID)
        text(s, x - I(0.05), base + I(0.06), fw + I(0.1), I(0.2), cap, size=NOTE, color=SUB, align=C)
    column(s, RX, "협력 검토의 근거와 한계", [
        "○ **근거**: 대표 절연막 재료(SiO₂)를 두께 100 nm에서 직접 측정",
        "- 열전도도 약 1.4 W/mK, 알려진 SiO₂ 값과 일치",
        "- 공중에 뜬 얇은 막의 열복사 측정은 EUV pellicle과 유사",
        "○ **한계**: __막 자체의 값으로 계면 열저항은 미포함__",
        "- 띠와 전극을 한 몸으로 제작해 접촉 열저항의 영향 제거",
        "- 제품 웨이퍼의 막이 아닌 별도 제작 시편, 논문의 목적은 열복사 연구"])
    fig_title(s, RX + I(0.08), I(4.05), "절연막과 계면의 차이")
    table(s, [("구분", "절연막", "계면"),
              ("뜻", "전기를 막는 재료의 층 (SiO₂, low-k 등)", "두 층이 맞닿은 면"),
              ("두께", "있음 (관심 범위 50~200 nm)", "거의 없음"),
              ("재는 값", "열전도도 (W/mK)", "계면 열저항 (mm²K/W)"),
              ("확인 내용", "기공, 조성, 공정 차이", "접합 상태, 박리, 약한 접합"),
              ("교수팀 실적", "SiO₂ 100 nm 측정 (2019)", "측정 실적 미확인, 계산 논문 1편 (2026)")],
          RX + I(0.08), I(4.29), (0.95, 2.4, 2.35), size=NOTE, row_h=0.32, pad=0.08)
    text(s, RX + I(0.08), I(6.29), CW - I(0.16), I(0.2), "**HBM 접합층**: 접합막과 위아래 계면을 합친 층, 열저항도 합쳐진 값으로 측정", size=NOTE)
    source(s, "리본: Shin 외 (2019), UC San Diego 시절 연구. 계면 계산: Yu 외 (2026)")


def s_heat():
    s = slide("별첨: 측정 용어 (열전도와 열복사)", "**열전도는 물질을 통해**, **열복사는 전자기파로** 이동. 기판 위 박막은 열전도 중심")
    column(s, LX, "열전도와 열복사 비교", None)
    pw = I(2.7)
    for x, name, sub in ((LX + I(0.08), "열전도", "맞닿은 물질을 따라 이동"), (LX + CW - I(0.08) - pw, "열복사", "떨어져 있어도 적외선으로 이동")):
        y, bw, bh, mw = I(2.32), I(0.62), I(0.62), pw - I(1.24)
        text(s, x, I(2.05), pw, I(0.2), [[(name + ": ", {"bold": True}), (sub, {"color": SUB})]], size=NOTE, align=C)
        if name == "열전도":  # 물질로 이어진 두 물체: 원자 배열과 화살표
            box(s, x + bw, y + I(0.11), mw, I(0.4), fill=SILVER)
            for i in range(8):
                box(s, x + bw + mw * (i + 0.5) / 8 - I(0.045), y + I(0.17), I(0.09), I(0.09), fill=SUB, shape=MSO_SHAPE.OVAL)
            box(s, x + bw + I(0.2), y + I(0.33), mw - I(0.4), I(0.12), fill=BLUE, shape=MSO_SHAPE.RIGHT_ARROW)
        else:  # 빈 공간을 건너는 물결 3줄
            for j in range(3):
                x0, x1, yy = x + bw + I(0.12), x + bw + mw - I(0.2), y + I(0.11 + 0.2 * j)
                pts = [(x0 + (x1 - x0) * k / 60, yy + I(0.05) * math.sin(2 * math.pi * k / 15)) for k in range(61)]
                fb = s.shapes.build_freeform(round(pts[0][0]), round(pts[0][1]))
                fb.add_line_segments([(round(a), round(b)) for a, b in pts[1:]], close=False)
                sh = plain(fb.convert_to_shape(), None, BLUE, 1.25)
                sh.fill.background()
                box(s, x1, yy - I(0.05), I(0.1), I(0.1), fill=BLUE, shape=MSO_SHAPE.CHEVRON)
        for bx, lab, on in ((x, "뜨거움", True), (x + pw - bw, "차가움", False)):
            box(s, bx, y, bw, bh, fill=INK if on else MIST, line=INK if on else LINE)
            text(s, bx, y, bw, bh, lab, size=NOTE, bold=True, color=WHITE if on else INK, align=C, anchor=MID)
    table(s, [("구분", "열전도 (conduction)", "열복사 (radiation)"),
              ("전달 주체", "원자의 진동, 전자", "표면이 내보내는 전자기파 (실온에서 주로 적외선)"),
              ("물질", "필요", "불필요, 진공에서도 전달"),
              ("재료의 값", "열전도도 (W/mK)", "방사율 (0~1)"),
              ("모양의 영향", "굵고 짧을수록 많이 이동", "표면이 넓을수록 많이 방출"),
              ("온도의 영향", "온도 차이에 비례", "절대온도의 네제곱 차이에 비례"),
              ("생활 속 예", "국에 담근 숟가락 손잡이가 뜨거워짐", "떨어져 있는 모닥불의 따뜻함"),
              ("MI 활용", "막, 계면의 열물성과 빈 공간(void) 확인", "적외선 카메라의 비접촉 온도 측정")],
          LX + I(0.08), I(3.2), (1.05, 2.15, 2.5), size=NOTE, row_h=0.41, pad=0.08)
    column(s, RX, "측정 대상에 따른 비중", [
        "○ **웨이퍼 위의 막**: 열이 대부분 기판으로 이동해 __열전도 중심__",
        "- 협력 후보인 박막, 계면 열물성 측정이 여기에 해당",
        "○ **기판에서 띄운 나노 시편**: 길고 얇을수록 열복사 비중 증가",
        "- 교수팀은 두 열을 나누어 측정하는 연구 수행",
        "- 방사율 3.4배(2026), 열복사 3.5배(2023)는 모두 열복사 결과"], h=I(2.4))
    fx = RX + I(0.08)
    fig_title(s, fx, I(4.05), "띄운 SiO₂ 리본의 전도와 복사 열 컨덕턴스 비교 (nW/K, 두께 100 nm, 폭 10 µm)")
    rows = []
    for L, c, r in ((100, 14, 2.4), (300, 4.7, 7.3), (600, 2.3, 14.7)):
        rows += [(f"길이 {L} µm   열전도", c, f"{c:g}", True), ("열복사", r, f"{r:g}", False)]
    for k in range(3):
        fig_bars(s, fx, I(4.33 + 0.72 * k), rows[2 * k:2 * k + 1], unit=0.235, name_w=1.6)
        fig_bars(s, fx + I(0.97), I(4.33 + 0.72 * k + 0.25), rows[2 * k + 1:2 * k + 2], unit=0.235, name_w=0.63)
    source(s, "막대는 두 경로에 1 K 차이를 따로 준 자체 계산 예 (실온, 방사율 0.2, 표면 등온 가정). 대류는 진공 측정이라 제외")


def s_terms():
    s = slide("별첨: 측정 용어 (온도 분해능과 열 컨덕턴스)", "**0.1 mK는 0.0001 ℃**, 표면 10 K 가열 시 **0.01% 결함 신호(1 mK)의 1/10**")
    column(s, LX, "온도 분해능 (K, mK)", [
        "○ **단위**: 온도 차이로는 1 K = 1 ℃, 1 mK = 0.001 ℃",
        "○ **온도 분해능**: 구분할 수 있는 가장 작은 온도 차이",
        "- 값이 작을수록 약한 결함 신호까지 검출",
        "- 정확도(실제 온도와 맞는 정도)와 다른 지표, 200 mK는 정확도",
        "○ **결함 신호와 비교**: 표면을 10 K 가열하면 0.01% 신호는 1 mK",
        "- 0.1 mK는 구분 가능, __15 mK는 0.15%보다 큰 신호만 구분__"])
    fig_title(s, LX + I(0.08), I(4.02), "온도 차이의 크기 비교 (오른쪽으로 갈수록 큰 온도 차이)")
    fig_log(s, LX + I(0.08), I(4.1), CW - I(0.16), [(1e-4, "0.1 mK"), (1e-3, "1 mK"), (1e-2, "10 mK"), (.1, "100 mK"), (1, "1 K")], 6e-5, 1.4,
            ["분해능",
             ("띄운 소자 (2019년)", 1e-4, None, "0.1 mK = 0.0001 ℃", True), ("주사 열현미경(SThM)", .015, None, "15 mK = 0.015 ℃", True),
             "참고 (분해능이 아닌 값)",
             ("체온계 표시 간격", .1, None, "0.1 ℃", False), ("센서 웨이퍼 정확도", .2, None, "200 mK = 0.2 ℃", False),
             "표면을 10 K 가열할 때 결함이 만드는 온도 차이",
             ("신호 변화 0.01%", 1e-3, None, "1 mK", False), ("신호 변화 0.1%", 1e-2, None, "10 mK", False), ("신호 변화 1%", .1, None, "100 mK", False)],
            name_w=1.45, rh=0.21)
    column(s, RX, "열 컨덕턴스 (W/K)", [
        "○ **정의**: 양쪽 온도가 1 K 다를 때 1초에 흐르는 열",
        "- 값이 작을수록 단열 효과 증가",
        "○ **측정 하한이 작을 때**: 열이 조금만 흐르는 시편도 측정 가능",
        "○ **소자의 값이 작을 때**: 열이 갇혀 __적은 전력으로 큰 온도 변화__",
        "- 발열이 문제인 HBM, logic 칩에서는 반대로 불리"])
    fx = RX + I(0.08)
    fig_title(s, fx, I(3.95), "같은 가열 전력(1 nW)에서의 온도 차이 (정상 상태)")
    fig_bars(s, fx, I(4.21), [("열 컨덕턴스 10 nW/K", 0.1, "0.1 K", False), ("열 컨덕턴스 5 nW/K", 0.2, "0.2 K", False),
                              ("열 컨덕턴스 1 nW/K", 1, "1 K", True)], unit=3.3, name_w=1.55, rh=0.27)
    fig_title(s, fx, I(5.16), "열 컨덕턴스가 작을 때의 이점과 적용 분야")
    table(s, [("구분", "이점", "적용 분야"),
              ("측정 하한 (0.25 pW/K)", "작고 얇은 시편 측정", "나노리본, 나노섬유, 원자층 재료를 하나씩 평가"),
              ("소자의 값", "적은 전력으로 온도 상승", "적외선 센서 (감도 향상, 응답은 지연), 상변화 메모리 전환 에너지 절감, 열전 소자")],
          fx, I(5.4), (1.45, 1.45, 2.8), size=NOTE, row_h=0.4, pad=0.08)
    source(s, "신호와 온도 차이는 단순 계산 (잡음, 배경 차이 제외). 적용 분야: Lee 외 (2025), Ning 외 (2022), Yu 외 (2020)")


def s_scale():
    s = slide("측정 가능한 크기 범위", "교수팀 시편은 **100 nm~600 µm**, 결함은 **지름보다 얕을 때** 유리 (계산), 10~20 nm는 어려움")
    column(s, LX, "기술별 관측 범위와 교수팀 시편 범위", None)
    fig_log(s, LX + I(0.08), I(2.05), CW - I(0.16),
            [(1, "1 nm"), (10, "10 nm"), (100, "100 nm"), (1e3, "1 µm"), (1e4, "10 µm"), (1e5, "100 µm"), (1e6, "1 mm")], 1, 1e6,
            ["다른 기관의 기술: 구분하거나 검출한 크기",
             ("E-beam 검사", 10, None, "10 nm 미만", False), ("탐침 SThM", 10, 40, "10 nm 미만~40 nm", False),
             ("피코초 초음파", 100, None, "선폭 100 nm", False), ("열반사 이미징", 200, 3000, "0.2~3 µm", False),
             "교수팀: 측정한 시편의 크기 (결함 분해능이 아님)",
             ("나노섬유 지름", 100, None, "100 nm 미만", True), ("띄운 시편, 두께", 100, None, "100 nm", True),
             ("3ω, Cu 막 두께", 300, None, "300 nm", True), ("띄운 시편, 폭", 6280, 11500, "6~12 µm", True),
             ("띄운 시편, 길이", 5e4, 6e5, "50~600 µm", True)],
            name_w=1.25, bands=[(100, 6e5, "교수팀 시편: 두께 100 nm~길이 600 µm"), (10, 20, "10~20 nm")], rh=0.36)
    column(s, RX, "크기별 측정 가능 여부", [
        "○ **100~600 µm: 시편은 가능, 결함은 조건부**",
        "- 기판에서 띄운 길이 50~600 µm 시편 측정",
        "- 결함은 지름보다 얕게 있을 때 신호 변화 약 1% 이상 (자체 계산)",
        "○ **100 nm~12 µm: 조건부 가능**",
        "- 막 두께 100, 300 nm와 리본 폭 6~12 µm 시편 측정",
        "- 결함이면 표면 가까이에 있을 때만 구분",
        "○ **10~20 nm: 어려움**",
        "- 교수팀 시편은 100 nm 안팎이 최소, E-beam과 SThM의 영역",
        "- 100 nm 두께 리본 안의 15 nm void 신호는 측정 한계보다 약 180~700배 작음",
        "○ **유의점**: __시편 크기는 결함 분해능이 아님__",
        "- 시편 전체의 평균값을 재는 방식이라 결함 위치 정보 없음",
        "- 100~600 µm 결함의 실제 검출 실적은 미확인"], h=I(4.7))
    source(s, "void 계산 조건: 리본 폭 6.28 µm, 길이 50~100 µm, 감도 0.25 pW/K (Shin 외, 2019). 빈 점은 표시값 미만",
           "비교 기술: Yang 외 (2025), Illienko 외 (2025), Bahk 외 (2019), Menges 외 (2016), Bonam 외 (2014), Mills (1999). 교수팀: Wang 외 (2024), Liu 외 (2023), Shin 외 (2019)")


def s_deep():
    s = slide("깊은 층 결함 검사 적용 한계", "계산상 구분 가능한 void 크기는 **깊이에 비례**, 깊이 50 µm에서 **약 10~50 µm**")
    column(s, LX, "열 신호의 특성", [
        "○ **크기 한계**: 온도계가 아닌 __열의 번짐__이 원인",
        "- void 신호는 (지름 ÷ 깊이)의 세제곱에 가깝게 감소",
        "○ **배경 영향**: bump, 배선에 의한 자리별 차이가 void 신호보다 크면 구분 불가",
        "○ **적합 용도**: 깊은 층은 작은 void보다 넓은 약한 접합 선별에 유리",
        "○ **유리한 조건**: 표면에서 수 µm 안의 얕은 계면, 열저항 자체가 관심인 경우"])
    fig_title(s, LX + I(0.08), I(4.4), "열을 이용한 결함 검출 방식별 수준 (교수팀과 회사는 두 번째 방식)")
    table(s, [("방식", "대상 결함", "현재 수준"),
              ("결함이 열을 냄", "short, leak, 저항성 open", "불량 분석용 상용 장비 (전기 인가 필요)"),
              ("결함이 열을 막음", "void, 박리, 약한 접합", "연구 단계 (얇은 실리콘 아래 결함 영상화)"),
              ("재료 변화로 열 신호 변화", "이온 주입 손상, 막 품질", "양산 inline 계측 (표면 공정 변화 모니터링)")],
          LX + I(0.08), I(4.64), (1.55, 1.6, 2.55), size=NOTE, row_h=0.46, strong=(2,), pad=0.08)
    column(s, RX, "깊이별 구분 가능한 void 크기", None)
    fig_void(s, RX + I(0.08), I(2.05), CW - I(0.16), I(4.45))
    source(s, "실리콘 속 원판 모양 void 하나, 센서 크기는 깊이와 비슷하다고 가정한 자체 계산. 실제 적층 칩은 더 불리. 초음파: Nagano 외 (2023)")


def s_range():
    s = slide("50~200 nm 대상의 활용 범위", "두께 50~200 nm **박막의 열물성 측정**은 가능, **결함 크기와 선폭**은 적용 어려움")
    column(s, LX, "두께 50~200 nm 박막: 열물성 측정 가능", [
        "○ **측정 하한**: 200 nm 미만도 측정 가능",
        "- 교수팀 3ω 방식(전극을 가열해 측정)은 Cu 300 nm 실적, 하한은 확인 필요",
        "○ **계면 영향**: 얇을수록 커져 __두께가 다른 시편의 비교__ 필요",
        "- 전체 열저항 중 계면 비중: 50 nm 막 약 42~56%, 200 nm 막 약 15~24%",
        "○ **우선 대상**: __절연막(low-k)__, 상변화 재료, Ru와 W 배선 막",
        "- Cu는 4점 저항 측정으로 대부분 추정 가능해 이점 부족"])
    fig_title(s, LX + I(0.08), I(3.85), "열 측정에 성공한 막 두께")
    fig_log(s, LX + I(0.08), I(4.07), CW - I(0.16), [(10, "10 nm"), (100, "100 nm"), (1e3, "1 µm"), (1e4, "10 µm")], 10, 1e4,
            [("Al₂O₃ (3ω, 타 연구팀)", 17, 119, "17~119 nm", False), ("Cu (열반사, 타 연구팀)", 27, 5000, "27 nm~5 µm", False),
             ("Mo, Co, Ir (열반사, 타 연구팀)", 25, 100, "25~100 nm", False), ("SiO₂ (띄운 시편, 교수)", 100, None, "100 nm", True),
             ("Cu (3ω, 교수팀)", 300, None, "300 nm", True)],
            name_w=1.95, bands=[(50, 200, "관심 두께 50~200 nm")], rh=0.37)
    column(s, RX, "결함 크기, 선폭 50~200 nm: 적용 어려움", [
        "○ **부분 검사**: 정해 둔 자리만 평가 가능해 우선순위 낮음",
        "- 100 nm void의 신호 변화 약 0.1%, __무작위로 생기는 결함은 누락__",
        "○ **치수(dimension) 계측**: 두께는 간접 측정, 선폭은 사례 미확인",
        "- 열전도도를 5% 틀리면 100 nm 막에서 약 5 nm 오차"])
    fig_title(s, RX + I(0.08), I(3.6), "깊이 100 nm void의 신호 변화 (지름 1 µm 레이저 기준)")
    fig_bars(s, RX + I(0.08), I(3.86), [("void 지름 50 nm", 0.02, "약 0.02%", False), ("void 지름 100 nm", 0.1, "약 0.1%", False),
                                        ("void 지름 200 nm", 1, "약 1%", False)], unit=3.4, name_w=1.3, rh=0.27)
    fig_title(s, RX + I(0.08), I(4.85), "치수 계측의 기존 장비 비교")
    table(s, [("대상", "열 측정", "기존 장비"),
              ("투명 막 두께", "간접 측정, 열전도도 값 필요", "타원계측: 두께 반복성 0.002 nm"),
              ("금속 막 두께", "20~100 nm Au, Al 사례", "피코초 초음파: 50 nm~3 µm"),
              ("선폭, pitch, 깊이", "직접 측정 사례 미확인", "OCD: 한 점 2초 미만")],
          RX + I(0.08), I(5.09), (1.25, 2.1, 2.35), size=NOTE, row_h=0.36, pad=0.08)
    source(s, "void 신호는 열을 완전히 막는 조건의 자체 계산 (레이저 지름이 깊이의 10배라 앞 장보다 작음). 장비 사양: Onto Innovation (2026), KLA-Tencor (2007), Film Sense",
           "계면 비중은 Al₂O₃ 측정값(Paterson 외, 2020)으로 자체 계산. 막 두께 사례: Islam 외 (2026), Islam 외 (2024), Liu 외 (2023), Paterson 외 (2020), Shin 외 (2019), Schmidt 외 (2010)")


def s_time():
    s = slide("측정 시간과 양산 적용 조건", "**상용 열반사 장비 9점**은 최대 약 14분, 전면 순차 검사는 **가정상 약 79시간**")
    column(s, LX, "웨이퍼 한 장 측정 시간", None)
    d = 86400
    fig_log(s, LX + I(0.08), I(2.05), CW - I(0.16), [(1, "1초"), (60, "1분"), (3600, "1시간"), (d, "1일"), (30 * d, "1개월"), (365 * d, "1년")],
            1, 1.6e8, ["열 측정 (센서 1개 기준)",
                       ("9점 표본\n점당 1~90초".replace("\n", ", "), 9, 810, "9초~14분", True),
                       ("49점 표본, 점당 1~90초", 49, 4410, "49초~74분", True),
                       ("칩 전체, 50 µm 간격", 400, None, "약 7분", False),
                       ("웨이퍼 전체, 50 µm 간격", 2.827e5, None, "약 79시간", False),
                       ("웨이퍼 전체, 1 µm 간격", 7.069e7, None, "약 2.2년", False),
                       "비교 장비", ("타원계측, 49점 표본", 150, None, "2.5분", False),
                       ("초음파(SAM), 웨이퍼 전체", 600, 2400, "10~40분", False)],
            name_w=1.75, rh=0.4)
    text(s, LX + I(0.08), I(6.2), CW - I(0.16), I(0.36), "로그 눈금. 이동, 정렬, 웨이퍼 교체 시간 제외. 간격 측정은 50 µm에서 점당 10 ms, 1 µm에서 점당 1 ms 가정, 칩은 10×10 mm",
         size=NOTE, color=SUB, spacing=1.05)
    column(s, RX, "양산 적용 조건", [
        "○ **측정 시간**: 몇 점만 측정하면 확보 가능",
        "- 열파 방식 inline 장비도 점당 약 1초",
        "- 점당 시간을 줄일수록 온도 분해능 저하",
        "○ **시료 준비**: __시간보다 큰 제약__",
        "- 금속막 또는 전극이 필요해 제품 웨이퍼 적용 제약",
        "- monitor 웨이퍼, 시편 측정에 적합",
        "○ **측정 영역**: 상용 열반사 장비는 300 mm 웨이퍼에서 150×150 mm만 측정",
        "○ **적용 방향**: 양산 검사보다 __개발 단계의 막 열물성 측정__부터 시작"], h=I(3.4))
    fig_title(s, RX + I(0.08), I(4.92), "막 열물성 측정 방식 비교")
    table(s, [("구분", "레이저 열반사", "3ω (전기 측정)"),
              ("시료 준비", "얇은 금속막 증착", "막 위에 전극 제작"),
              ("점당 시간", "1~90초 (제조사 사양)", "미공개 (연구실 확인 필요)"),
              ("교수팀 실적", "열물성 측정 실적 미확인", "Cu 박막 300 nm")],
          RX + I(0.08), I(5.16), (1.1, 2.3, 2.3), size=NOTE, row_h=0.34, pad=0.08)
    source(s, "출처: Laser Thermal FASTR, Film Sense, Nova 자료, DTU 학위논문(열파 방식). 나머지는 자체 계산")


def s_company():
    s = slide("히트메트릭엑스 개발 현황", "**적층 칩 접합 결함 검사 장비** 개발 중, 검출 성능 미공개로 **시편 검증** 선행 필요")
    column(s, LX, "회사 개요", None)
    table(s, [("항목", "내용"),
              ("설립", "2025-09, 대전 유성구. Shin 교수 대표, KAIST 기계공학과 교수 공동창업"),
              ("사업", "소재, 박막, 계면 열전도도 측정 서비스. 패키지 내부 열, 결함 측정 장비 개발"),
              ("첫 목표", "HBM 등 적층 칩의 접합 결함 검사 장비, 이후 inline 장비로 확장"),
              ("단계", "매출 없음, 시드 투자 유치 중 (2026-09 기준)"),
              ("특허", "싱가포르 핵심 기술 1건 출원, 공개 문서 미확인"),
              ("협력 기관", "NUS, KAIST, GIST")],
          LX + I(0.08), I(2.05), (0.95, 4.75), size=10, row_h=0.42, pad=0.08)
    text(s, LX + I(0.08), I(5.2), CW - I(0.16), I(1.4), [
        "○ **미공개 항목**: __최소 void 크기, 깊이 분해능, 측정 시간__, HBM 시편 실측 결과",
        "○ **비교 기술**: lock-in thermography가 적층 칩 불량 분석에 사용 중, 마이크로 열센서의 이점은 데이터로 확인 필요"], gap=0.6)
    column(s, RX, "측정 원리", [
        "○ **가열 주파수 변경**: 주파수에 따라 민감한 깊이가 달라 층별 신호 분리 시도",
        "- 마이크로 열센서로 신호의 크기와 시간차(위상) 측정",
        "○ **물리적 한계**: 깊을수록 열이 옆으로 번져 __깊은 층의 작은 void 구분 어려움__",
        "○ **대상**: 칩과 칩 사이의 접합 불량 (회로 pattern 결함이 아님)"])
    fig_title(s, RX + I(0.08), I(3.85), "가열 주파수별 열 확산 길이 추정 (두께 50 µm 칩 14장, 실리콘만 가정한 자체 계산)")
    fig_depth(s, RX + I(0.08), I(4.05), CW - I(0.16), I(2.45))
    source(s, "출처: 회사 홈페이지, 더벨 (2026-09-16), 피렌체의식탁 (2026-12). 제3자의 성능 검증 자료 없음, 그림은 회사 사양이 아님")


def s_hbm():
    s = slide("HBM 후공정 적용 범위", "결함 찾기보다 **접합층 열저항**이 적합, 교수팀 실적이 없어 **측정법 확인 선행**")
    column(s, LX, "HBM 구조 크기와 구분 가능한 결함", [
        "○ **구조 크기**: bump, TSV, die가 µm 단위라 10~20 nm pattern보다 유리",
        "○ **판단 기준**: 결함 크기가 아닌 __깊이 대비 크기__",
        "- die 한 장(50 µm) 아래: 지름 약 10 µm에서 신호 0.01%, 50 µm에서 1%",
        "- 적층 완료 후(700 µm 가정): 약 140 µm에서 0.01%, 700 µm에서 1%",
        "○ **측정 시점**: 한 장을 쌓은 직후가 유리",
        "- 적층 중 측정 가능 여부는 자사 담당팀 확인 필요"])
    fig_title(s, LX + I(0.08), I(3.85), "HBM 구조의 크기 비교")
    fig_log(s, LX + I(0.08), I(4.07), CW - I(0.16), [(100, "100 nm"), (1e3, "1 µm"), (1e4, "10 µm"), (1e5, "100 µm"), (1e6, "1 mm")], 100, 1e6,
            [("Hybrid bonding 패드층 두께", 450, 550, "450, 550 nm", True), ("TSV 지름", 2e3, 5e3, "2~5 µm", True), ("Microbump (HBM4 전망)", 1e4, None, "약 10 µm", True),
             ("Microbump (HBM3E)", 2e4, 3e4, "20~30 µm", True), ("DRAM die 두께", 3e4, 5e4, "30~50 µm", True), ("적층 높이 (HBM4 규격)", 7.75e5, None, "775 µm", True)],
            name_w=1.95, bands=[(1e4, 5e4, "50 µm 아래 void의 신호 0.01~1% 구간")], rh=0.33)
    column(s, RX, "HBM 공정별 활용 판단", [])
    table(s, [("구조, 공정", "열로 얻는 정보", "판단"),
              ("접합층 (bump, hybrid bonding)", "재료, 공정 조건별 열저항 비교", "사전 검토"),
              ("접합 절연막 (시험 시편)", "두께 50~200 nm 막의 열전도도, 기공 변화", "가능성 높음"),
              ("박리, 넓은 void, 약한 접합", "한 장 적층 후 칩 단위 선별", "사전 검토"),
              ("발열 분포, 열전도 지도", "TSV와 접합층의 자리별 차이", "사전 검토"),
              ("개별 bump의 crack, void", "X선이 유리 (20 µm bump 관찰 사례)", "우선순위 낮음"),
              ("100 nm급 void", "10 µm void보다 신호 약 100만 배 작음", "부적합")],
          RX + I(0.08), I(2.06), (2.05, 2.6, 1.05), size=NOTE, row_h=0.32, strong=(1,), pad=0.08)
    text(s, RX + I(0.08), I(4.42), CW - I(0.16), I(0.75), [
        "○ **접합층을 먼저 보는 이유**: __얇아도 열저항이 큼__",
        "- 초음파, X선은 모양을 보는 방법이라 열저항 값은 확인 불가",
        "- 측정 사례는 모두 타 기관의 레이저 방식, 교수팀 실적은 미확인"])
    fig_title(s, RX + I(0.08), I(5.32), "층별 열저항 비교 (mm²K/W)")
    fig_bars(s, RX + I(0.08), I(5.58), [("실리콘 50 µm", 0.34, "약 0.34", False), ("Hybrid bonding 패드층 약 1 µm", 0.63, "0.46~0.63", True),
                                        ("산화막 접합층 200, 470 nm", 0.5, "0.2, 0.5", False)], unit=3.6, name_w=2.1, rh=0.27)
    source(s, "void 신호는 자체 계산. 패드층은 Chen 외 (2026) 측정값으로 환산(상부 3 W/mK 고정, 막대는 최댓값), 산화막은 Zandavi 외 (2024). 구조 크기: Semiconductor Engineering")


def s_beyond():
    s = slide("HBM 외 활용 분야", "**EUV pellicle 방사율 측정**은 추가 후보, **고온 측정 가능 여부** 확인 선행")
    column(s, LX, "분야별 활용 판단", [])
    table(s, [("분야", "MI 측정 대상", "판단"),
              ("EUV pellicle", "열처리 조건별 방사율", "사전 검토"),
              ("배선층, 후면 전력 배선(BSPDN)", "층별 열전도도", "사전 검토"),
              ("웨이퍼 테스트 온도 제어", "고전력 테스트 중 칩 온도", "사전 검토"),
              ("이종 기판 접합 (SiC 등)", "웨이퍼 위치별 계면 열저항", "우선순위 낮음"),
              ("3D NAND 적층막", "산화막, 질화막 적층의 열전도도", "우선순위 낮음")],
          LX + I(0.08), I(2.06), (2.25, 2.35, 1.1), size=NOTE, row_h=0.36, strong=(1,), pad=0.08)
    text(s, LX + I(0.08), I(4.42), CW - I(0.16), I(2.1), [
        "○ **선정 기준**: __열 자체가 품질을 좌우하는 분야__",
        "○ **BSPDN**: 서버 칩 hotspot 온도 최대 14 ℃ 상승 (imec 계산)",
        "- 배선층을 약 100 nm 깊이 단위로 측정한 타 연구팀 사례",
        "○ **웨이퍼 테스트**: TSMC 열전 냉각 과제 참여로 이해 충돌 확인 필요",
        "○ **3D NAND**: 적층막을 직접 측정한 사례 미확인",
        "○ **부적합**: pattern 결함, 선폭, overlay는 기존 광학, E-beam 장비가 유리"])
    column(s, RX, "EUV pellicle 방사율 측정", [
        "○ **문제**: 진공 속 얇은 막은 열이 주로 복사로 이동",
        "- 방사율이 낮으면 온도가 올라 주름과 손상 발생",
        "○ **접점**: 교수팀이 100 nm 리본의 열복사를 직접 측정",
        "- 방사율 3.4배(2026), 열복사 3.5배(2023) 증가 확인",
        "○ **확인 사항**: __600 ℃ 이상에서의 측정 가능 여부__",
        "- 2023년 리본 측정은 100~400 K(최고 약 127 ℃), 넓은 막 실적 미확인"])
    fig_title(s, RX + I(0.08), I(4.02), "열처리별 방사율과 가열 시 막 온도 (20 nm MoSi₂ 막, 1.5 W/cm²)")
    fig_bars(s, RX + I(0.08), I(4.32), [("열처리 600 ℃ (막 온도 608 ℃)", 0.439, "0.439", True), ("열처리 없음 (막 온도 643 ℃)", 0.375, "0.375", False),
                                        ("열처리 900 ℃ (막 온도 729 ℃)", 0.277, "0.277", False)], unit=5.6, name_w=2.3, rh=0.36)
    text(s, RX + I(0.08), I(5.52), CW - I(0.16), I(0.22), "**활용안**: 열처리 조건별 비교, 사용에 따른 변화는 추가 검증 (자사 담당팀 확인 필요)", size=LV3)
    source(s, "pellicle: Kim 외 (2025, 한양대). 배선층: Huang 외 (2026), IEEE Spectrum (2025, imec 기고)")


def s_plan():
    s = slide("협력 제안", "**박막 열물성**부터 시작해 **HBM 모사 시편**으로 확대, 접합 결함은 blind 검증 후 판단")
    column(s, LX, "박막, 접합층 열물성 측정", [
        "○ **문제**: 막이 얇을수록 bulk 값과 달라 문헌값 사용 시 발열 해석 오차 발생",
        "○ **제안**: 비기밀 시험 시편 3종 측정 후 __상용 열반사 장비 값__과 대조",
        "- 두께에 따라 늘어나는 열저항은 막, 남는 값은 계면으로 구분",
        "- HBM은 접합층을 모사한 시편으로 재료, 공정 조건별 열저항 비교",
        "○ **기대효과**: 발열 해석에 __실측값 적용__, MI는 기공과 접합 상태의 지표 후보 확보",
        "○ **성공 기준**: 반복 측정 편차, 기준값과의 차이, 상용 장비 대비 이점",
        "- 허용 오차는 자사 담당팀 확인 필요"])
    fx, fw = LX + I(0.08), CW - I(0.16)
    fig_title(s, fx, I(4.28), "시편 구성안: 두께 3종 (막과 계면 값을 나누기 위한 구성)")
    base = I(5.6)
    for k, nm in enumerate((50, 100, 200)):
        cx, bw = fx + fw * (k + 0.5) / 3, I(1.5)
        fh = I(0.004 * nm)
        box(s, cx - bw / 2, base, bw, I(0.28), fill=SILVER)
        box(s, cx - bw / 2, base - fh, bw, fh, fill=INK)
        text(s, cx - I(0.9), base - fh - I(0.24), I(1.8), I(0.2), f"{nm} nm", size=NOTE, bold=True, align=C)
        text(s, cx - bw / 2, base, bw, I(0.28), "기판", size=NOTE, color=SUB, align=C, anchor=MID)
    text(s, fx, I(6.02), fw, I(0.4), ["**측정 대상**: 절연막, 상변화 재료, Ru와 W 배선 막", "**기준 시편**: Cu (전기저항 값과 일치 여부 확인용)"], size=NOTE, align=C, gap=0.15)

    column(s, RX, "적층 칩 접합 결함 검증", [
        "○ **문제**: 접합 계면의 void, 박리는 외관으로 확인 불가",
        "- 1 µm void inline 검출을 발표한 상용 장비 있음 (제조사 발표)",
        "○ **제안**: 결함 정보를 가린 비기밀 시편 측정 후 초음파 결과와 대조",
        "○ **기대효과**: __기존 장비가 놓치는 결함의 검출 여부__ 확인",
        "○ **성공 기준**: 최소 검출 지름, 미검출률, 오검출률, 시편당 시간",
        "- 필요 수준은 자사 담당팀 확인 필요"])
    fx = RX + I(0.08)
    fig_title(s, fx, I(4.28), "시편 구성안: void 지름 4종 (깊이 대비), 무결함 구역은 그림 생략")
    top, dep = I(4.9), I(0.42)
    for k, (r, sig) in enumerate(((0.2, "신호 약 0.01%"), (0.5, None), (1, "신호 약 1%"), (2, None))):
        cx, bw = fx + fw * (k + 0.5) / 4, I(1.24)
        box(s, cx - bw / 2, top, bw, I(0.98), fill=SILVER)
        box(s, cx - dep * r / 2, top + dep, dep * r, I(0.09), fill=WHITE, line=INK, shape=MSO_SHAPE.OVAL)
        text(s, cx - I(0.7), top - I(0.24), I(1.4), I(0.2), f"깊이의 {r:g}배", size=NOTE, bold=True, align=C)
        if sig:
            text(s, cx - I(0.7), top + I(0.7), I(1.4), I(0.2), sig, size=NOTE, align=C)
    text(s, fx, I(6.02), fw, I(0.4), [f"**확인 내용**: 깊이 대비 지름에 따른 검출 한계 (신호 값은 {SLIDES.index(s_deep) + 1}장의 계산 조건)", "**정답**: 시편 제작 때 확인한 위치와 크기, **비교 대상**: 초음파 검사 결과"], size=NOTE, align=C, gap=0.15)


def s_step():
    s = slide("추진 단계와 확인 사항", "**사내 수요 확인** 후 비기밀 시편 3~5종의 **blind 측정**으로 확대 여부 판단")
    steps = [("① 수요 확인", "열물성 값, 접합 검사가\n필요한 부서 확인\n(수요가 없으면 종료)"), ("② 첫 미팅", "박막은 연구실, 접합은 회사와\n공개 정보로 30분 미팅"),
             ("③ NDA, 시편 준비", "수요가 확인된 주제부터\n비기밀 시편 3~5종"), ("④ blind 측정", "정답을 가린 측정,\n기존 분석, 검사 결과와 대조"),
             ("⑤ 확대 판단", "주제별 기준 충족 시\n공동 평가로 확대")]
    g = I(0.3)
    fw = (W - 2 * M - g * 4) / 5
    for i, (head, body) in enumerate(steps):
        x, on = M + i * (fw + g), i == 4
        box(s, x, BODY_TOP, fw, I(0.42), fill=INK if on else SILVER, line=INK if on else LINE)
        box(s, x, BODY_TOP + I(0.42), fw, I(0.88), fill=INK if on else WHITE, line=INK if on else LINE)
        text(s, x, BODY_TOP, fw, I(0.42), head, size=14, bold=True, color=WHITE if on else INK, align=C, anchor=MID)
        text(s, x + I(0.05), BODY_TOP + I(0.42), fw - I(0.1), I(0.88), body.split("\n"), size=LV3, color=WHITE if on else INK,
             align=C, anchor=MID, spacing=1.0, gap=0.1)
        if not on:
            box(s, x + fw + g / 2 - I(0.08), BODY_TOP + I(0.5), I(0.16), I(0.3), fill=GRAY, shape=MSO_SHAPE.CHEVRON)
    no = lambda *fs: ", ".join(str(SLIDES.index(f) + 1) for f in fs) + "장"
    y, lw, rx = I(2.98), I(7.3), M + I(7.65)
    column(s, M, "위험과 대응", None, y=y, w=lw)
    table(s, [("확인 사항", "내용", "대응"),
              ("경쟁사 과제", "교수의 TSMC 후원 과제 참여 이력", "진행 여부, 독점 조항, 결과물 소유권을 첫 미팅에서 확인"),
              ("계약 상대", "원천기술은 NUS에서 개발, 교수가 회사 대표 겸임", "특허 권리자와 회사의 사용권 확인"),
              ("회사 규모", "매출 없음 (2026-09 기준), 장비 개발 중", "장비 구매 대신 시편 검증부터 시작"),
              ("정보 유출", "방문 연구자, 졸업생의 반도체 기업 진출", "NDA 전 공개 정보만 논의, 시편은 비기밀 시험 구조로 한정"),
              ("기술 범위", "웨이퍼 단위 측정, 결함 검출 실적 미확인", "정답을 아는 시편으로 성능 확인 후 과제 범위 결정"),
              ("측정 능력", "장비 목록과 칩 상태의 측정 성능 미공개", f"측정 품질과 기술 진척도를 질문지로 확인 ({no(s_ask, s_grr)})")],
          M, y + I(0.42), (0.95, 2.95, 3.4), size=10, row_h=0.4, pad=0.08)
    column(s, rx, "자사 담당팀이 정할 항목", None, y=y, w=W - M - rx)
    table(s, [("항목", "정할 내용", "관련 장"),
              ("수요 부서, 일정", "측정값이 필요한 부서와 단계별 시점", no(s_result)),
              ("허용 기준", "기준값과의 차이, 3σ, P/T, 장비 간 차이", no(s_plan, s_ask, s_grr)),
              ("구분할 공정 차이", "기공, 두께, 접합 조건의 최소 차이", no(s_ask)),
              ("결함 검출 기준", "void 지름과 깊이, 미검출률, 오검출률", no(s_plan, s_ask)),
              ("측정 시점", "HBM 적층 중 측정 가능한 단계", no(s_hbm)),
              ("측정 시간", "웨이퍼 한 장, 칩 하나에 쓸 수 있는 시간", no(s_time))],
          rx, y + I(0.42), (1.2, 2.483, 1.0), size=10, row_h=0.4, pad=0.08)
    note_line(s, I(6.4), "확대 기준", "**박막**: 반복 편차와 기준값 차이가 합의 범위 이내, 상용 장비 대비 이점 / **접합**: 미검출률, 오검출률 확인 후 기존 검사보다 검출력 또는 속도 우위")
    note_line(s, I(6.69), "유의점", f"시편 3~5종은 가능성 확인용. 양산 적용은 반복 재현성을 따로 평가한 뒤 판단 ({no(s_grr)})")


def s_ask():
    s = slide("확인 요청 사항", "온도 기반 측정의 **양산 반복 재현성**과 **측정 품질** 실측 자료 요청")
    column(s, M, "공통 질문: 측정 품질", None, w=W - 2 * M)
    table(s, [("항목", "뜻", "질문", "요청 자료"),
              ("양산 반복 재현성", "양산 조건에서도 같은 값이 나오는 정도", "온도를 재는 방식이 주변 온도, 접촉 상태가 변해도 양산에 쓸 만큼 반복, 재현되는지", f"평가 결과 또는 계획 ({SLIDES.index(s_grr) + 1}장 조건)"),
              ("정확도", "기준값에 가까운 정도", "기준 시편의 알려진 값과 평균 몇 % 차이인지, 교정 방법과 주기", "기준 시편 측정값, 측정 불확도"),
              ("정밀도", "반복성과 재현성을 합친 측정값의 흔들림", "흔들림이 허용 공차와 구분하려는 공정 차이보다 충분히 작은지", "GR&R 결과, 공차 대비 비율(P/T)"),
              ("반복성", "같은 조건에서 연속 측정할 때의 흔들림", "그대로 두고 10회, 시편을 다시 올리며 10회 측정한 값의 3σ", "회차별 원본 측정값"),
              ("재현성", "조건이 바뀔 때의 흔들림", "날짜, 작업자가 바뀔 때의 3σ", "조건별 원본 측정값"),
              ("Tool to tool matching", "같은 시편이면 어느 장비로 재도 같은 값", "장비(연구실은 소자) 2대 이상으로 같은 위치를 잰 값의 차이, 보정 전후 비교", "보유 대수, 장비별 측정값")],
          M, I(1.97), (1.7, 3.0, 5.23, 2.4), size=10, row_h=0.268, strong=(1,), pad=0.08)
    y, wd = I(3.93), (1.0, 2.8, 1.9)
    column(s, LX, "교수팀: 기술적 가능성", None, y=y)
    table(s, [("항목", "질문", "공개 자료로 확인한 내용"),
              ("막 두께 하한", "기판 위 50~200 nm 절연막의 측정 가능 여부, 오차", "Cu 300 nm 실적, 하한 미확인"),
              ("막과 계면", "막의 열전도도와 계면 열저항을 나누어 측정하는 방법", "SiO₂ 막 실적, 계면은 미확인"),
              ("실제 시편", "웨이퍼, 칩에 센서를 댄 상태의 온도 분해능", "0.1 mK는 진공에서 띄운 시편 기준"),
              ("고온 측정", "600 ℃ 이상, 얇고 넓은 막의 방사율 측정 여부", "100~400 K 실적만 확인"),
              ("시료와 시간", "필요한 전극, 시편 크기, 시편당 준비와 측정 시간", "전극 제작 필요, 시간 미공개"),
              ("상용 장비 대비", "상용 열반사 장비보다 나은 점 (오차, 반복성)", "비교 자료 미확인")],
          LX + I(0.08), y + I(0.4), wd, size=NOTE, row_h=0.335, pad=0.08)
    column(s, RX, "히트메트릭엑스: 기술 진척도", None, y=y)
    table(s, [("항목", "질문", "공개 자료로 확인한 내용"),
              ("개발 단계", "현재 단계(원리 검증, 시제품, 고객 평가)와 일정", "장비 개발 중 (2026-09 기준)"),
              ("검출 성능", "void 깊이와 크기별 검출확률, 정상 칩 오판율", "미공개"),
              ("실측 자료", "단면 분석 정답 대비 검출, 누락, 오검출 건수", "미공개, 제3자 검증 자료 미확인"),
              ("측정 조건", "칩 접촉 여부, 접촉 시 손상과 오염, 센서 수명", "접촉 여부 설명 없음"),
              ("속도와 양산", "정렬, 냉각을 포함한 칩당 시간, inline 전환 계획", "inline 확장 목표만 공개"),
              ("기존 기술 대비", "lock-in thermography, 초음파 검사보다 나은 점", "비교 자료 미확인")],
          RX + I(0.08), y + I(0.4), wd, size=NOTE, row_h=0.335, pad=0.08)
    source(s, "허용 기준(오차, 3σ, 장비 간 차이, 최소 검출 크기)은 자사 담당팀 확인 필요. 미공개 자료는 NDA 후 요청")


def s_grr():
    s = slide("확인 요청 사항: 양산 반복 재현성", "**온도 분해능 0.1 mK는 반복 재현성이 아님**, 조건별 **실측 자료**로 양산 적용 판단")
    column(s, LX, "온도 기반 측정에서 값이 흔들리는 요인", None)
    table(s, [("요인", "측정값에 주는 영향", "요청 자료"),
              ("주변, 웨이퍼 온도", "기준 온도와 남은 열에 따라 온도 상승값 변화", "주변, chuck, 시편의 온도 기록과 안정화 조건"),
              ("센서 접촉, 재장착", "접촉 열저항과 위치 차이가 신호에 포함", "접촉 압력, 재장착 전후 측정값"),
              ("센서 drift, 교정", "저항과 가열 전력이 변해 온도 환산값 이동", "기준 시편 추이, 교정 주기, 센서 교체 이력"),
              ("시편 표면, 금속막", "거칠기, 오염, 금속막 두께에 따라 결과 변화", "표면 상태별 측정값, 금속막을 다시 입힌 결과"),
              ("계산에 넣는 값", "막 두께, 비열의 오차가 열전도도에 반영", "입력값 목록과 결과에 주는 영향")],
          LX + I(0.08), I(2.02), (1.3, 2.2, 2.2), size=NOTE, row_h=0.42, pad=0.08)
    text(s, LX + I(0.08), I(4.78), CW - I(0.16), I(1.7), [
        "○ **핵심 질문**: 온도 기반 측정이 __양산에 적용할 만한 반복 재현성__을 갖는지",
        "- 0.1 mK는 띄운 소자 하나가 구분한 온도 차이",
        "- 열전도도와 결함 판정이 매번 같게 나오는지는 공개 자료 없음",
        "○ **양산 요건**: 웨이퍼, 날짜, 장비가 바뀌어도 허용 공차 안의 같은 결과"], gap=0.6)
    column(s, RX, "평가 조건 제안", None)
    table(s, [("평가", "조건", "확인할 지표"),
              ("단기 반복", "같은 시편, 같은 위치에서 고정 10회, 재장착 10회", "반복성 3σ"),
              ("조건 간 재현", "시편 10개 × 장비 2대 × 3일 × 작업자 2명 × 재장착 2회 (240회)", "GR&R, P/T, 장비 간 차이"),
              ("장기 안정성", "4주 동안 교대마다 기준 시편 측정", "장기 drift, 교정 전후 차이"),
              ("결함 판정", "정답을 가린 결함 칩과 정상 칩 (정상 칩 299개 이상)", "검출확률, 정상 칩 오판율")],
          RX + I(0.08), I(2.02), (1.05, 2.95, 1.7), size=NOTE, row_h=0.42, pad=0.08)
    fig_title(s, RX + I(0.08), I(4.38), "참고: 공개된 반복성 수치")
    table(s, [("측정 방식", "반복성", "조건"),
              ("레이저 열반사 (FASTR)", "0.5% 미만", "제조사 사양 (동적 반복성)"),
              ("열파 방식 (Therma-Probe)", "0.3% 미만 (1σ)", "제조사 발표, 이온 주입 후 열처리한 웨이퍼의 장기 측정"),
              ("교수팀, 히트메트릭엑스", "미공개", "확인 요청 대상")],
          RX + I(0.08), I(4.62), (1.75, 1.15, 2.8), size=NOTE, row_h=0.36, strong=(3,), pad=0.08)
    text(s, RX + I(0.08), I(6.13), CW - I(0.16), I(0.36), "대상과 통계 기준이 달라 수치끼리 직접 비교 불가. 정상 칩 299개에서 오판이 0건이면 오판율 1% 미만으로 판단 가능 (95% 신뢰수준)", size=NOTE, color=SUB, spacing=1.05)
    source(s, "요인은 자체 정리 (접촉 열저항: Menges 외, 2016). 횟수와 조건은 제안값, 합격 기준은 자사 담당팀 확인 필요. 반복성: Laser Thermal, Bakshi 외 (2002)")


def s_eod():
    s = prs.slides.add_slide(prs.slide_layouts[6])
    text(s, I(1), I(3.35), W - I(2), I(0.8), "E.O.D", size=40, bold=True, align=C, anchor=MID).name = "Title"


# 마지막 장의 참고 자료: (report.md 의 번호, 설명, 링크를 거는 매체 이름). 묶음마다 최근 순, 날짜 없는 자료는 뒤
REFS = [
    ("교수팀 논문", [
        (11, "Wen 외 (2026), h-BN/SiO₂ 이중층의 열복사", "Nano Lett."),
        (12, "Yu 외 (2026), GaN/BAs 계면 열전달 계산", "Adv. Sci."),
        (9, "Li 외 (2025), 포논 폴라리톤의 열전도", "ACS Nano"),
        (10, "Wen 외 (2025), F₁₆CuPc 나노리본의 열전도도", "Nanoscale"),
        (8, "Li 외 (2024), 폴라리톤 열전달", "ACS Nano"),
        (18, "Wang 외 (2024), 고분자 나노섬유의 열전도도", "Nano Lett."),
        (6, "Li 외 (2023), Ge₂Sb₂Te₅/SiO₂ 나노리본 열복사", "Nanoscale"),
        (5, "Liu 외 (2023), Cu 박막의 3ω 측정", "Appl. Phys. Lett."),
        (7, "Zhang 외 (2023), 초고속 음향 신호 분석", "Photoacoustics"),
        (4, "Shin 외 (2019), SiO₂ 리본의 열복사 측정", "Nat. Commun.")]),
    ("교수팀, 회사, 기관 자료", [
        (3, "NUS와 TSMC 공동 연구 시작 (2024-05-30)", "NUS CDE"),
        (1, "HEAT Lab 교수 소개", "HEAT Lab"),
        (2, "HEAT Lab 구성원", "HEAT Lab"),
        (26, "히트메트릭엑스 회사 소개", "heatmetric.com"),
        (27, "히트메트릭엑스 연혁, 측정 서비스", "heatmetric.com"),
        (24, "싱가포르 전자현미경, X선 분석 시설", "NTU FACTS"),
        (25, "싱가포르 나노 분석 시설", "A*STAR IMRE")]),
    ("박막, 접합층 열물성 논문", [
        (20, "Chen 외 (2026), hybrid bonding 층의 열전도도", "arXiv"),
        (21, "Zhang 외 (2026), SiOx 접합 계면의 열전달", "arXiv"),
        (65, "Huang 외 (2026), 배선층의 깊이별 열전도도", "arXiv"),
        (44, "Islam 외 (2026), Mo, Co, Ir 배선 재료", "arXiv"),
        (63, "Kim 외 (2025), EUV pellicle용 막의 방사율", "Nanomaterials"),
        (57, "Lee 외 (2025), HBM hybrid bonding의 열 문제", "Electronics"),
        (52, "Islam 외 (2025), Ru, W 박막의 열전도도", "Adv. Funct. Mater."),
        (43, "Islam 외 (2024), Cu 박막의 열전도도", "Nat. Commun."),
        (22, "Zandavi 외 (2024), 산화막 접합층의 열저항", "J. Appl. Phys."),
        (66, "Guo 외 (2024), Si/SiC 접합 계면 열전달 지도", "arXiv"),
        (56, "Ning 외 (2022), 저열전도 상변화 메모리", "arXiv"),
        (45, "Paterson 외 (2020), Al₂O₃ 박막의 열전도도", "J. Appl. Phys."),
        (51, "Alam 외 (2014), low-k 절연막의 열전도도", "J. Electron. Mater."),
        (46, "Schmidt 외 (2010), 금속 박막 열반사 측정", "J. Appl. Phys."),
        (68, "Lin 외 (2000), low-k 막의 기공 분석", "MRS Proc.")]),
    ("장비 회사 자료", [
        (35, "Onto Innovation, HBM void의 초음파 검사 (2026)", "SPIE 초록"),
        (62, "Excillum, X선의 HBM bump 관찰 (2025)", "Excillum"),
        (19, "Onto Innovation, 3D interconnect 공정 관리 (2025)", "Nasdaq"),
        (36, "KLA-Tencor, 이온 주입 계측 Therma-Probe (2007)", "AVS"),
        (49, "KLA-Tencor, 2007 연차보고서 (OCD 속도)", "KLA"),
        (39, "Nova, 3D NAND 계측의 과제", "Nova"),
        (47, "Laser Thermal, FASTR 열반사 장비 사양", "Laser Thermal"),
        (69, "Laser Thermal, 열물성 위탁 측정 서비스", "Laser Thermal"),
        (50, "Film Sense, 타원계측 장비 사양", "Film Sense"),
        (34, "Thermo Fisher, ELITE DX 장비 사양", "Thermo Fisher"),
        (38, "KLA-Tencor, 식각용 센서 웨이퍼", "KLA")]),
    ("열 측정, 결함 검사 논문", [
        (40, "Guo 외 (2026), 3D 적층 칩의 열저항 지도", "arXiv"),
        (17, "Yang 외 (2025), 열반사 현미경", "arXiv"),
        (16, "Illienko 외 (2025), 피코초 초음파 구조 계측", "Nano Lett."),
        (37, "Nagano 외 (2023), 접합 계면 void의 원인", "ECS JSS"),
        (53, "Vera-Londono 외 (2022), SThM 열 분석", "Nanoscale Adv."),
        (55, "Yu 외 (2020), 적외선 센서 (볼로미터)", "Micromachines"),
        (23, "Bahk 외 (2019), 열반사 이미징 리뷰", "NSF 저장소"),
        (30, "Lin (2018), 적층 칩의 lock-in thermography", "ISTFA"),
        (41, "Bae 외 (2017), 적층 구조 열원의 깊이 추정", "PMC"),
        (14, "Menges 외 (2016), 동작 중인 소자의 SThM", "Nat. Commun."),
        (13, "Bonam 외 (2014), EUV mask E-beam 검사", "IBM Research"),
        (31, "Zheng 외 (2013), pW/K 미만의 열 측정", "Rev. Sci. Instrum."),
        (32, "Kim 외 (2012), 초고진공 SThM", "ACS Nano"),
        (33, "Sadat 외 (2011), pW 분해능 열량계", "Appl. Phys. Lett."),
        (48, "Petersen (2009), 열파 방식 측정 시간", "DTU 학위논문"),
        (67, "Bakshi 외 (2002), 열파 방식의 장기 반복성", "ECS 초록"),
        (15, "Mills (1999), SThM 분해능과 산화막 아래 void", "학위논문")]),
    ("기사", [
        (29, "히트메트릭엑스 대표 인터뷰 (2026-12)", "피렌체의식탁"),
        (28, "히트메트릭엑스 대표 인터뷰 (2026-09-16)", "더벨"),
        (58, "HBM TSV의 크기와 제조 과제 (2026)", "Semiconductor Engineering"),
        (60, "HBM4의 microbump 유지 (2026)", "Semiconductor Engineering"),
        (54, "Onto Innovation, 금속 막 초음파 계측 (2026)", "Semiconductor Engineering"),
        (61, "Hot Chips 2026의 HBM 패키지 발표 (2026)", "ServeTheHome"),
        (59, "HBM bump 결함과 검사 (2025)", "Semiconductor Engineering"),
        (64, "미래 칩의 발열 문제, imec 기고 (2025)", "IEEE Spectrum"),
        (42, "Onto Innovation, 중적외선 CD (2022)", "Semiconductor Engineering")]),
]


def link(run, url):
    """글자에 원문 링크를 건다. hlinkClr 는 테마의 링크 색 대신 글자 색을 쓰게 하는 PowerPoint 확장이다."""
    run.hyperlink.address = url
    h = run._r.rPr.find(qn("a:hlinkClick"))
    h.append(parse_xml('<a:extLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:ext uri="{A12FA001-AC4F-418D-AE19-62706E023703}">'
                       '<ahyp:hlinkClr xmlns:ahyp="http://schemas.microsoft.com/office/drawing/2018/hyperlinkcolor" val="tx"/></a:ext></a:extLst>'))


def s_refs():
    urls = {int(n): u for n, u in re.findall(r"^(\d+)\. \[.+\]\((\S+)\)$", (HERE / "report.md").read_text(encoding="utf8"), re.M)}
    used = [n for _, g in REFS for n, _, _ in g]
    assert sorted(used) == sorted(urls), f"report.md 참고 자료와 REFS 가 다름: {sorted(set(used) ^ set(urls))}"
    papers = sum(len(g) for name, g in REFS if "논문" in name)
    s = slide("별첨: 참고 자료", f"논문 {papers}건, 기사와 기관, 장비 자료 {len(used) - papers}건. **파란 글자를 누르면 원문으로 이동**")
    gap, lh = I(0.3), 0.167
    w = round((W - 2 * M - gap * 2) / 3)
    for c in range(3):  # 한 열에 두 묶음
        x, y = M + c * (w + gap), I(1.5)
        for name, items in REFS[2 * c:2 * c + 2]:
            column(s, x, f"{name} ({len(items)}건)", None, y=y, w=w)
            y += HEAD_H + I(0.08)
            tb = text(s, x, y, w, I(lh * len(items)), [[(t + ", ", {}), (where, {"color": BLUE})] for _, t, where in items], size=NOTE, gap=0)
            for p, (n, _, _) in zip(tb.text_frame.paragraphs, items):
                p.line_spacing = Pt(12)
                link(p.runs[-1], urls[n])
            y += I(lh * len(items) + 0.12)


# 항상 보여주는 본 장표, E.O.D, 별첨(보충 설명과 용어 설명) 순서. 참고 자료가 맨 마지막 장
SLIDES = [s_cover, s_result, s_fields, s_team, s_device, s_scale, s_deep, s_range, s_time, s_company, s_hbm, s_beyond, s_plan, s_step, s_ask, s_grr,
          s_eod,
          s_ribbon, s_heat, s_terms, s_refs]

# report.md 에 그대로 있어야 하는 수치. 보고서를 고쳐 하나라도 없어지면 장표도 고쳐야 한다
FACTS = ["38편", "웨이퍼 결함 검사를 다룬 논문은 없습니다", "약 0.1 mK", "0.25 pW/K", "6,500배", "길이 50~600 µm", "180~700배", "1/180 이하", "0.46~0.63", "약 0.34", "470 nm에서 0.5 mm²K/W", "약 100만 배", "약 140~700 µm", "2~5 µm", "30~50 µm", "20 µm bump", "0.277~0.439", "608~729 ℃", "최대 14 ℃", "약 100 nm 깊이", "100~400 K(최고 약 127 ℃)", "79시간", "10~40분", "약 10~50 µm",
         "17~119 nm", "27 nm~5 µm", "25~100 nm", "약 0.02%", "약 5 nm 오차", "0.002 nm", "50 nm~3 µm", "2초 안", "9초~14분", "150×150 mm",
         "점당 약 1초", "전도 14, 복사 2.4", "전도 2.3, 복사 14.7", "346 W/mK", "3.5배", "3.4배", "약 0.3 W/mK", "0.2배, 0.5배, 1배, 2배", "50, 100, 200 nm", "3~5종", "약 1.7 µm", "0.5% 미만", "0.3% 미만(1σ)", "299개", "약 42~56%", "약 15~24%"]


def lang_parts(t):
    """글을 한글, 영문 구간으로 나눈다. 숫자, 공백, 기호는 앞 구간에 붙인다."""
    parts = []
    for ch in t:
        k = "ko-KR" if "\uac00" <= ch <= "\ud7a3" or "\u3131" <= ch <= "\u318e" else "en-US" if ch.isascii() and ch.isalpha() else None
        if parts and (k is None or parts[-1][0] in (None, k)):
            parts[-1] = [parts[-1][0] or k, parts[-1][1] + ch]
        else:
            parts.append([k, ch])
    return [(k or "ko-KR", x) for k, x in parts]


def finish(path):
    report = (HERE / "report.md").read_text(encoding="utf8")
    missing = [f for f in FACTS if f not in report]
    assert not missing, f"report.md 에 없는 수치: {missing}"
    for n, sl in enumerate(prs.slides, 1):
        for sh in sl.shapes:
            assert sh.top + sh.height <= BODY_BOTTOM + 2 and sh.left >= 0 and sh.left + sh.width <= W, f"{n}장 영역 밖: {sh.name}"
        for p in sl._element.iter(qn("a:p")):
            assert not re.search("[—·⟨⟩<>]", "".join(t.text or "" for t in p.iter(qn("a:t")))), f"{n}장 금지 기호"
            p.get_or_add_pPr().set("latinLnBrk", "0")  # 회사 마스터의 '한글 단어 잘림 허용'을 물려받지 않게
        # 교정 언어: 한글 run 은 ko-KR, 영문 run 은 en-US (PowerPoint 의 맞춤법 빨간 줄 방지)
        for r in list(sl._element.iter(qn("a:r"))):
            last = r
            for i, (lang, t) in enumerate(lang_parts(r.find(qn("a:t")).text or "")):
                cur = r if i == 0 else copy.deepcopy(r)
                if i:
                    last.addnext(cur)
                cur.find(qn("a:t")).text = t
                rPr = cur.get_or_add_rPr()
                rPr.set("lang", lang)
                rPr.set("altLang", "en-US" if lang == "ko-KR" else "ko-KR")
                last = cur
    prs.core_properties.title, prs.core_properties.author = "NUS Shin Sunmi 교수팀 MI 협력 검토", ""
    prs.save(path)
    print(f"wrote {path.name}, {len(prs.slides)} slides")


if __name__ == "__main__":
    for make in SLIDES:
        make()
    finish(HERE / "report.pptx")
