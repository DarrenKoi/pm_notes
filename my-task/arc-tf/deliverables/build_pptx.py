# -*- coding: utf-8 -*-
"""Auto Recipe Creation TF 독자별 deck (.pptx) 3종 생성.

    python my-task/arc-tf/deliverables/build_pptx.py          # 3종 모두
    python my-task/arc-tf/deliverables/build_pptx.py boss     # team | boss | exec | map 중 하나

  boss  담당 임원 보고 (arc-tf-proposal-rev2.pptx, 이전 보고본 arc-tf-proposal.pptx 는 보존): 01 기획안 요약 (왜 해야 하는가부터) + 핵심 개발 방향 1장 (exec와 같은 합본)
        본 장표 14장(피드백 8건의 답변을 모두 본 장표에서 답함) + E.O.D + 별첨 3장(각자 추진의 한계, 정량 효과 산출 근거, 확정 예정 사항).
        rev2 에서만 바뀌는 제목, 문구, 메모 줄은 REV2 플래그로 가른다 (2026-12-01 카운슬)
  team  팀원용 (arc-tf-team-full.pptx): boss deck + 업무 전략 1, 2, 공통 플랫폼 구조, 기술 설계(07) 상세 5장
        + BP사 협업 검토, 현업 엔지니어의 참여 방법, 확장성 근거
  map   피드백 검토 (arc-tf-feedback-map.pptx): 표지 + 피드백 내용 + 피드백별 답변, 검토, 논의 9장 + 추가 논의 사항.
        답변 장은 기존 슬라이드를 '피드백 N. 질문' 제목으로 다시 쓴 것 (answer()). 장표 반영 위치는 적지 않는다
  exec  최고 임원 보고 (arc-tf-exec-summary.pptx): 5장 (2026 추진 현황과 Lesson Learned, 핵심 개발 방향(업무 전략 합본), TF 구성, 개발 로드맵)

deck 은 01, 07, 08 .md 의 요약이다. 그 문서를 고치면 아래 슬라이드 내용도 같이 고친다
(자동 동기화 안 됨). 슬라이드 하나 = 함수 하나, 맨 아래 DECKS 가 deck 별 순서다. 필요: python-pptx. 한글 폰트: 맑은 고딕. 16:9, Windows PowerPoint 기준.

회사 스타일:
  Header  제목(좌측)만. 구분선은 회사 마스터 슬라이드 것을 쓴다
  Body    제목 아래 핵심 메시지 한 줄(무엇을, 어떻게, 언제까지) → 2~3 컬럼. 컬럼은 박스 없이 【머리】 14pt + 컬럼 폭 검정 1pt 실선(Lv1),
          그 아래 글머리 ○ 12pt(Lv2), - 11pt(Lv3), 문장 안 핵심어 밑줄. 약자 설명과 보충 설명은 9pt. footer 는 넣지 않는다 (2026-12-10)
          아래 좌표는 예전 배치 기준이고, build 가 본문을 BODY_TOP~BODY_BOTTOM 영역으로 옮기며 세로로 늘린다
  강조    **볼드**, __밑줄__ 표기를 본문 문자열에 직접 쓴다
"""
import copy
from lxml import etree
from pptx.oxml.ns import qn
import re
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent

FONT = "맑은 고딕"
# 회사에서 자주 쓰는 색 (2026-11-12 사용자 제공, 색 이름만 받았고 hex 값은 근사치):
#   빨강, 주황, 연한 분홍, 연한 파랑, 짙은 파랑, 베이지, 연노랑, 크림, 흰색, 검정,
#   짙은 회색, 진회색, 밝은 회색, 연회색
# 이 deck 은 그중 몇 개만 쓴다: 표와 텍스트 박스는 연회색(MIST), 밝은 회색(SILVER) 바탕에 검정(INK),
# 강조 상자는 검정(INK) 바탕 + 흰 글자, 나머지 상자는 밝은 회색 + 검정 글자 (2026-11-16 사용자 지시: 짙은 파랑 채움 대신).
# 짙은 파랑(BLUE)은 요약문의 중요 문구와 메모 머리말 같은 작은 글자에만 (글머리 기호는 검정), 연한 파랑(BLUE_PALE)은 표 강조 행, 주황은 관문, 최종 목표, "담당자 확인 필요" 문구에만.
# 아직 안 쓰는 색: 연한 분홍 FCE4E4, 연노랑 FFF2CC, 크림 FFF9E6, 베이지 F2E6D8
INK = RGBColor(0x26, 0x26, 0x26)     # 검정 (본문)
SUB = RGBColor(0x59, 0x59, 0x59)     # 짙은 회색 (보조 글자)
DARK = RGBColor(0x40, 0x40, 0x40)    # 진회색 (조직도 연결선)
GRAY = RGBColor(0xBF, 0xBF, 0xBF)    # 구분선, 화살표
LINE = RGBColor(0xD0, 0xD0, 0xD0)    # 박스 테두리
SILVER = RGBColor(0xD9, 0xD9, 0xD9)  # 밝은 회색 (표, 박스 머리줄)
MIST = RGBColor(0xF2, 0xF2, 0xF2)    # 연회색 (표 줄무늬, 텍스트 박스 바탕)
BLUE = RGBColor(0x0B, 0x3C, 0x8F)     # 짙은 파랑 (2026-11-16 더 진하게, 이전 1F5AA6)
BLUE_PALE = RGBColor(0xE8, 0xF0, 0xFA)
ORANGE = RGBColor(0xF3, 0x8B, 0x1F)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ASK, TBD = "담당자 확인 필요", ORANGE  # 빈칸 표시 문구와 색. 이 문구만 주황이 된다 (2026-12-22 사용자, 이전 빨간 <확인>)
LANE = [MIST, WHITE, MIST]  # 칸반 레인: 무채색 교대

W, H = Emu(12192000), Emu(6858000)  # exact 16:9 widescreen
M = Inches(0.5)
MSG_Y, MSG_H = Inches(0.75), Inches(0.45)  # 핵심 메시지: 제목(~0.61) 아래, 본문(BODY_TOP~) 위
COL_Y = Inches(2.08)
COL_H = Inches(4.35)
# 슬라이드 함수의 본문 좌표는 예전 배치(SRC_TOP~SRC_BOTTOM) 기준이다. build 가 저장 직전에 한 번에
# BODY_TOP~BODY_BOTTOM 으로 옮기면서 같은 비율로 늘린다. 본문 영역을 바꾸려면 이 두 값만 고친다.
SRC_TOP, SRC_BOTTOM = COL_Y, Inches(6.7)
BODY_TOP, BODY_BOTTOM = Inches(1.55), Inches(6.95)  # 슬라이드 아래 0.55 inch 는 마스터 footer 자리라 비워 둔다 (7.2 는 footer 를 침범했음)
STRETCH = (BODY_BOTTOM - BODY_TOP) / (SRC_BOTTOM - SRC_TOP)

prs = BLANK = None  # new_deck() 가 deck 마다 다시 만든다


def new_deck():
    global prs, BLANK
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    prs.part._element.find('{http://schemas.openxmlformats.org/presentationml/2006/main}sldSz').attrib.pop('type', None)
    BLANK = prs.slide_layouts[6]

MARK = re.compile(r"(\*\*.+?\*\*|__.+?__)")


# ---------- helpers ----------
def runs_of(t):
    """'**볼드**', '__밑줄__' 표기를 (text, opts) 조각으로 나눈다."""
    out = []
    for part in MARK.split(t):
        if not part:
            continue
        if part.startswith("**__") and part.endswith("__**"):
            out.append((part[4:-4], {"bold": True, "underline": True}))
        elif part.startswith("**"):
            out.append((part[2:-2], {"bold": True}))
        elif part.startswith("__"):
            out.append((part[2:-2], {"underline": True}))
        else:
            out.append((part, {}))
    return out


def ask_parts(t):
    """ASK 문구만 따로 칠할 수 있게 글을 나눈다."""
    return [p for p in re.split(f"({ASK})", t) if p]


def text(slide, x, y, w, h, paras, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=1.15, gap=0.45, name=None):
    """paras: str 또는 문단 목록. 문단은 str(표기 해석) 또는 (text, opts) 목록."""
    box = slide.shapes.add_textbox(x, y, w, h)
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = [paras] if isinstance(paras, str) else paras
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        if i:
            p.space_before = Pt(size * gap)
        for t, opt in (runs_of(para) if isinstance(para, str) else para):
            # 밑줄은 단어에만 긋는다: 띄어쓰기 자리까지 그으면 한글, 영문 경계에서 밑줄이 끊기거나 빈칸에 토막이 남는다 (2026-12-10 사용자)
            for piece in (re.split(r"( +)", t) if opt.get("underline") else ask_parts(t)):
                if not piece:
                    continue
                r = p.add_run()
                r.text = piece
                f = r.font
                f.name = FONT
                f.size = Pt(opt.get("size", size))
                f.bold = opt.get("bold", bold)
                f.underline = opt.get("underline", False) and not piece.isspace()
                f.color.rgb = opt.get("color", TBD if piece == ASK else color)
    return box


def box(slide, x, y, w, h, fill=MIST, line=None, shape=MSO_SHAPE.RECTANGLE, radius=0.08):
    s = slide.shapes.add_shape(shape, x, y, w, h)
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    # 선 없는 박스도 채움색 1pt 선을 둔다: 선은 경계 가운데에 그려져서, 선 있는 박스와 폭이 1pt 어긋나기 때문
    s.line.color.rgb = line or fill
    s.line.width = Pt(1)
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    return s


def header(s, title):
    # 제목: 회사 마스터 슬라이드에 맞춰 위로 0.27 inch, 왼쪽으로 0.2 inch 옮긴 자리 (2026-11-16).
    # 처음에는 0.4 inch 올렸으나 너무 위라서 조금 내렸다.
    # 0.5 inch 를 다 올리면 26pt 글자 윗부분이 슬라이드 밖으로 나가서 0.4 inch 까지만 올렸다
    text(s, M - Inches(0.2), Inches(0.15), W - 2 * M, Inches(0.46), title, size=26, bold=True, anchor=MSO_ANCHOR.MIDDLE, name="Title")
    # 제목 아래 2색 구분선은 그리지 않는다 (회사 마스터 슬라이드에 있음, 2026-11-16)


def message(s, msg, label=None):
    """제목 바로 아래 핵심 메시지 한 줄 (바탕 없음). 검정 글자, **표시한 중요 문구** 만 파랑. 위치가 고정이라 build 의 본문 이동에서 빠진다.
    label(피드백 장의 '답변')이 있으면 회색 머리말을 붙이고 한 줄에 들어가도록 글자를 18pt 로 줄인다."""
    runs = [(part, {"color": BLUE} if opt else {}) for part, opt in runs_of(msg)]  # **중요 문구** 는 파랑
    if label:
        runs = [(label + "  ", {"color": SUB})] + runs
    text(s, M + Inches(0.3), MSG_Y, W - 2 * M - Inches(0.6), MSG_H, [runs], size=18 if label else 20, bold=True, color=INK,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


REV2 = False  # build("boss") 가 켠다: rev2(담당 임원 보고본)에서만 제목, 문구, 메모 줄을 바꾸는 자리에 쓴다 (2026-12-01 카운슬)
TITLE = None  # answer() 가 넣어 두면 다음 slide() 한 번의 제목을 이것으로 바꾼다


def slide(title, msg):
    global TITLE
    answered = TITLE is not None  # 피드백 답변 장: 핵심 메시지가 곧 답변
    title, TITLE = TITLE or title, None
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = WHITE
    header(s, title)
    if msg:
        message(s, msg, "답변" if answered else None)
    return s


# 글 컬럼의 글자 크기 (2026-12-10 사용자): Lv1 【머리】 14pt, Lv2 ○ 12pt, Lv3 - 11pt, 약자 설명과 보충 설명 9pt.
# 글자가 작아져 남는 자리는 데이터, 차트, 표를 넣는 자리다
LV1, LV2, LV3, NOTE = 14, 12, 11, 9
# 표, 조직도, 그림 상자는 컬럼 밖(전체 폭)에서는 원래 크기 그대로 두고, 컬럼 안에 들어갈 때만 압축되게 글자를 줄인다
# (2026-12-10 사용자): 상자 제목은 Lv3, 상자 안 설명과 화살표 글은 NOTE
IN_COL = {"size": LV3, "sub_size": NOTE}
HEAD_H = Inches(0.32)  # 섹션 머리(【제목】)부터 구분선까지


def rule(s, x, y, w):
    """검정 1pt 실선. python-pptx 선은 테마의 선 효과(그라데이션, 그림자)를 물려받으므로 p:style 을 지워 단색으로 둔다."""
    c = s.shapes.add_connector(1, x, y, x + w, y)
    c.line.color.rgb, c.line.width = INK, Pt(1)
    c._element.remove(c._element.find(qn("p:style")))


def section(s, x, y, w, head):
    """Lv1 섹션 머리: 굵은 【렌티큘러 브래킷】 제목(14pt)을 구분선 가운데 위에 두고, 그 아래 컬럼 폭 전체를 덮는 검정 1pt 실선
    (2026-12-10 사용자). 색 박스(회색 머리줄 + 테두리 칸)를 대신한다. 본문은 호출한 쪽이 y + HEAD_H 아래에 쓴다."""
    text(s, x, y, w, HEAD_H - Inches(0.04), "【" + head + "】", size=LV1, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM)
    rule(s, x, y + HEAD_H, w)


def column(s, x, y, w, h, head, items, mark="○ "):
    """Lv1 【머리】 + 구분선, Lv2 글머리(○) 목록 12pt, 문장 안 핵심어는 __밑줄__. 박스와 채움은 없다."""
    section(s, x, y, w, head)
    text(s, x + Inches(0.08), y + HEAD_H + Inches(0.15), w - Inches(0.16), h - HEAD_H - Inches(0.15),
         [[(mark, {"color": INK, "bold": True})] + runs_of(t) for t in items], size=LV2, gap=0.6)


def two_col(s, left_head, left, right_head, right, y=COL_Y, h=COL_H):
    """두 컬럼 모두 【머리】 + 구분선. 좌 → 우로 읽는 흐름은 머리와 구분선이 잡으므로 사이 꺾쇠는 그리지 않는다 (2026-12-10)."""
    gap = Inches(0.6)
    cw = (W - 2 * M - gap) / 2
    column(s, M, y, cw, h, left_head, left)
    column(s, M + cw + gap, y, cw, h, right_head, right)


def node(s, x, y, w, h, title, sub=None, fill=MIST, fc=INK, size=14, sub_size=11, line=None):
    """그림용 둥근 상자: 제목 + 작은 설명. 컬럼 안에 넣을 때는 size, sub_size 를 줄인다 (IN_COL)."""
    box(s, x, y, w, h, fill=fill, line=line, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
    paras = [[(title, {"bold": True, "size": size, "color": fc})]]
    if sub:
        paras += [[(t, {"size": sub_size, "color": fc if fc == WHITE else SUB})] for t in sub.split("\n")]
    text(s, x + Inches(0.05), y, w - Inches(0.1), h, paras, size=size, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, spacing=1.0, gap=0.15)


def arrow(s, x0, y0, x1, y1, label=None, color=SUB, head=True, label_w=Inches(2.4), label_size=12):
    """그림용 화살표 (끝점에 삼각 머리). label은 선 위 가운데."""
    c = s.shapes.add_connector(1, *map(round, (x0, y0, x1, y1)))  # 소수 좌표는 discuss_line 이 다시 읽을 때 오류
    c.line.color.rgb = color
    c.line.width = Pt(1.75)
    if head:
        etree.SubElement(c.line._get_or_add_ln(), qn("a:tailEnd"), type="triangle")
    if label:
        text(s, (x0 + x1) / 2 - label_w / 2, min(y0, y1) - Inches(0.34), label_w, Inches(0.3), label, size=label_size,
             bold=True, color=color, align=PP_ALIGN.CENTER)


# ---------- 컬럼 안 시각 자료 (2026-12-10 사용자: 글자가 작아져 남는 컬럼 자리에 이해를 돕는 그림, 차트, 표를 넣음) ----------
# 글자는 컬럼 안 크기(상자 제목 LV3, 그 밖 NOTE). 수치는 장표에 이미 있는 것만 쓴다
EQUIP = ("CD-SEM", "Thickness", "Inspection")


def mini(s, x, y, w, h, lines, fill=MIST, fc=INK, size=NOTE, bold_first=True, line=None):
    """그림용 작은 상자 (9pt). 줄 안의 '\\n' 은 그 자리에서 줄을 바꾼다 (좁은 상자에서 한 단어만 다음 줄로 넘어가지 않게)"""
    box(s, x, y, w, h, fill=fill, line=line, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
    paras = [[(part, {"bold": bold_first and k == 0, "color": fc if (k == 0 or fc == WHITE) else SUB})]
             for k, t in enumerate(lines) for part in t.split("\n")]
    text(s, x + Inches(0.03), y, w - Inches(0.06), h, paras, size=size, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, spacing=1.0, gap=0.05)


def fig_title(s, x, y, w, t):
    """컬럼 안 그림 머리말: 9pt 파랑 볼드"""
    text(s, x, y, w, Inches(0.2), [[(t, {"bold": True, "color": BLUE})]], size=NOTE)


LANE_H, LANE_G = Inches(0.4), Inches(0.1)  # As-is, To-be 그림의 장비군 레인 높이와 간격
LANES_H = LANE_H * 3 + LANE_G * 2


def chevrons(s, x, y, w, h, steps, fill=MIST, line=LINE, size=NOTE, bold=False):
    """왼쪽에서 오른쪽으로 이어지는 개발 과정 띠. steps = [(제목, 설명)], '\n' 자리에서 줄을 바꾼다"""
    d, g = Inches(0.14), Inches(0.04)  # 꺾쇠 깊이, 조각 사이 틈
    sw = (w + (len(steps) - 1) * (d - g)) / len(steps)
    for k, (title, note) in enumerate(steps):
        sx = x + k * (sw - d + g)
        sh = box(s, sx, y, sw, h, fill=fill, line=line, shape=MSO_SHAPE.CHEVRON if k else MSO_SHAPE.PENTAGON)
        sh.adjustments[0] = d / min(sw, h * STRETCH)  # build 가 높이를 STRETCH 배로 늘린 뒤에도 깊이가 d 가 되게
        paras = [[(t, {"bold": bold, "size": size})] for t in title.split("\n")]
        paras += [[(t, {"size": NOTE, "color": SUB})] for t in note.split("\n") if t]
        lead = d if k else 0
        text(s, sx + lead, y, sw - d - lead, h, paras, size=size, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
             spacing=1.0, gap=0.05)


def brace(s, x, y, h):
    """레인 여러 줄을 하나로 묶는 오른쪽 중괄호"""
    b = s.shapes.add_shape(MSO_SHAPE.RIGHT_BRACE, x, y, Inches(0.16), h)
    b.fill.background()
    b.line.color.rgb, b.line.width = INK, Pt(1)
    b.shadow.inherit = False


def lanes(s, x, y, lw):
    """장비군 이름 3칸 (검정). 레인마다 윗변 y 를 돌려준다"""
    ys = [y + Inches(0.3) + i * (LANE_H + LANE_G) for i in range(len(EQUIP))]
    for ly, eq in zip(ys, EQUIP):
        mini(s, x, ly, lw, LANE_H, [eq], fill=INK, fc=WHITE, size=LV3)
    return ys


def fig_silos(s, x, y, w):
    """As-is: 장비군 레인마다 같은 개발 과정 띠가 되풀이된다 (2026-12-10 사용자: 표는 임팩트가 없음, 반복되는 느낌의 그림으로)"""
    fig_title(s, x, y, w, "As-is: 같은 개발 과정을 장비군마다 되풀이")
    lw, nw = Inches(1.05), Inches(0.9)
    fx = x + lw + Inches(0.08)
    fw = w - lw - nw - Inches(0.4)
    ys = lanes(s, x, y, lw)
    for ly in ys:
        chevrons(s, fx, ly, fw, LANE_H, [("화면 조작\n엔진", ""), ("AI 모델\n평가, 운영", ""), ("Workflow\n작성 및 구현", "")])
    brace(s, fx + fw + Inches(0.08), ys[0], LANES_H)
    text(s, x + w - nw, ys[0], nw, LANES_H, [[("같은 개발", {"bold": True})], [("3회 반복", {"bold": True})]], size=LV3,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, spacing=1.0, gap=0.1)


def fig_shared(s, x, y, w):
    """To-be: 장비군 세 레인이 공통 플랫폼의 개발 과정 띠 하나로 모인다"""
    fig_title(s, x, y, w, "To-be: 공통 플랫폼 하나로 공동 대응")
    lw = Inches(1.05)
    ys = lanes(s, x, y, lw)
    brace(s, x + lw + Inches(0.08), ys[0], LANES_H)
    fx = x + lw + Inches(0.32)
    chevrons(s, fx, ys[0], x + w - fx, LANES_H,
             [("화면 조작 엔진", "공통"), ("AI 모델\n평가, 운영", "공통"), ("Workflow DB", "셋업 노하우\n지식 자산화")],
             fill=SILVER, line=SILVER, size=LV3, bold=True)


def fig_bars(s, x, y, w, title, rows, unit):
    """가로 막대: rows = [(이름, 값, 막대 옆 글, 강조)]. 막대 길이 = 값 * unit"""
    fig_title(s, x, y, w, title)
    lw, bh = Inches(1.2), Inches(0.24)
    for k, (name, v, label, strong) in enumerate(rows):
        yy = y + Inches(0.28 + 0.32 * k)
        text(s, x, yy, lw, bh, [[(name, {"bold": True})]], size=NOTE, anchor=MSO_ANCHOR.MIDDLE)
        box(s, x + lw, yy, unit * v, bh, fill=INK if strong else SILVER)
        text(s, x + lw + unit * v + Inches(0.1), yy, Inches(2.0), bh, [[(label, {"bold": strong})]], size=NOTE, anchor=MSO_ANCHOR.MIDDLE)


def fig_units(s, x, y, w, title, groups):
    """인원 구성 막대: groups = [(묶음 이름, [(칸 글, 인원, 채움, 글자색, 테두리)])]. 칸 폭 = 인원 비례"""
    fig_title(s, x, y, w, title)
    gg = Inches(0.15)
    total = sum(n for _, cells in groups for _, n, *_ in cells)
    u = (w - gg * (len(groups) - 1)) / total
    gx = x
    for name, cells in groups:
        gw = u * sum(n for _, n, *_ in cells)
        text(s, gx, y + Inches(0.26), gw, Inches(0.2), [[(name, {"bold": True})]], size=NOTE, align=PP_ALIGN.CENTER)
        cx = gx
        for label, n, fill, fc, line in cells:
            mini(s, cx + Inches(0.02), y + Inches(0.5), u * n - Inches(0.04), Inches(0.3), [label], fill=fill, fc=fc, line=line)
            cx += u * n
        gx += gw + gg


def small_table(s, rows, x, y, widths, row_h=Inches(0.22)):
    """컬럼 안 표: 9pt, 칸 위아래 여백을 줄임"""
    t = table(s, rows, x, y, widths, size=NOTE, row_h=row_h, bold_col0=True)
    for r in t.rows:
        for c in r.cells:
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.margin_left = c.margin_right = Inches(0.08)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
    return t


def col_x(i, n=2, gap=Inches(0.6)):
    """n 컬럼 중 i 번째 컬럼의 (글 왼쪽 x, 글 폭): column() 의 안쪽 여백과 같게"""
    cw = (W - 2 * M - gap * (n - 1)) / n
    return M + i * (cw + gap) + Inches(0.08), cw - Inches(0.16)


def note_line(s, y, label, body):
    text(s, M, y, W - 2 * M, Inches(0.3), [[(label + "  ", {"bold": True, "color": BLUE})] + runs_of(body)], size=LV3)


def table(s, rows, x, y, widths, size=14, row_h=Inches(0.45), bold_col0=False, shade=None, border=False, col0_color=None):
    """border=True 는 표 둘레에 검정 바깥선. col0_color 는 첫 칸 글자색."""
    t = s.shapes.add_table(len(rows), len(rows[0]), x, y, sum(widths, Inches(0)), row_h * len(rows)).table
    for j, wd in enumerate(widths):
        t.columns[j].width = wd
    for i, row in enumerate(rows):
        hl = shade(row) if (shade and i) else False
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = SILVER if i == 0 else (BLUE_PALE if hl else (MIST if i % 2 == 0 else WHITE))
            c.margin_left = c.margin_right = Inches(0.12)
            tf = c.text_frame
            tf.word_wrap = True
            if border:
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf.paragraphs[0].text = ""
            for part in ask_parts(val):
                r = tf.paragraphs[0].add_run()
                r.text = part
                r.font.name, r.font.size = FONT, Pt(size)
                r.font.bold = i == 0 or (bold_col0 and j == 0) or hl
                r.font.color.rgb = TBD if part == ASK else (col0_color if (col0_color and i and j == 0) else INK)
    if border:
        o = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, sum(widths, Inches(0)), row_h * len(rows))
        o.fill.background(); o.line.color.rgb = INK; o.line.width = Pt(1.25); o.shadow.inherit = False
    return t


def s_cover(title="Auto Recipe Creation TF 구성 기획안",
            sub="레시피 셋업 자동화 공통 플랫폼"):  # 표지
    s = prs.slides.add_slide(BLANK)
    text(s, Inches(1.0), Inches(2.95), W - Inches(2.0), Inches(0.8), title, size=40, bold=True, align=PP_ALIGN.CENTER)  # 가로 가운데, 세로는 중앙보다 조금 위
    if sub:
        text(s, Inches(1.0), Inches(3.85), W - Inches(2.0), Inches(0.5), sub, size=18, color=SUB, align=PP_ALIGN.CENTER)

def s_eod():  # 항상 보여주는 본 장표와 별첨 사이 구분 (2026-12-22 사용자)
    s = prs.slides.add_slide(BLANK)
    text(s, Inches(1.0), Inches(3.35), W - Inches(2.0), Inches(0.8), "E.O.D", size=40, bold=True,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, name="E.O.D")


def s_effects():  # 효과
    s = slide("기대 효과와 측정 지표",
              "장비군별 **기준선 측정** 후 **2027-07**에 2028~2029 목표 수치 확정")
    metrics = [("효과", "측정 지표", "현재", "목표", "타겟 시점"),
               ("지식 자산화", "단위 작업(파일 열기, 이미지 확인 등) 목록 중 Agent가 엔지니어 개입 없이 수행에 성공한 비율", "0%", "확정 예정", "2027 연말"),
               ("ARC 적용 비율", "Recipe 의뢰 수 대비 ARC를 적용한 Recipe 비율", "담당자 확인 필요", "1차 장비군 90% 이상 (지향점)", "2029"),
               ("Agent 개입 범위", "Recipe당 셋업 단계 중 ARC Agent가 진행한 비율", "0%", "2027-07 확정", "2028"),
               ("셋업 시간 단축", "Recipe 1건 셋업 경과 시간", "대상 구간 실측 예정", "2027-07 확정", "2028")]
    table(s, metrics, M, COL_Y, [Inches(2.3), Inches(5.3), Inches(1.9), Inches(1.8), Emu(W - 2 * M - Inches(11.3))],
          size=14, row_h=Inches(0.46), bold_col0=True, shade=lambda r: r[4].startswith("2027"))
    text(s, M, Inches(4.75), W - 2 * M, Inches(0.8),
         [[("확정 시점  ", {"bold": True, "color": BLUE})] + runs_of("기준선 선발대 2027-02, 2차 2027-08 / 장비군별 점검 기준 2027-01 말 / 지식화 목표는 시범 실측 후 확정 / 2028~2029 목표 수치 2027-07")],
         size=13, color=SUB, spacing=1.0)

def s_status(cu=False):  # 2026 추진 현황과 Lesson Learned. cu=True 는 세 컬럼 아래 Computer-use 설명 띠 (KPI 장표, 2026-12-08)
    s = slide("2026 ARC 추진 현황",
              "장비군별 ARC 진행 중, **ARC 고도화**를 위해 **하이브리드 방식** 필요")
    gap = Inches(0.3)
    cw = (W - 2 * M - 2 * gap) / 3
    ch = Inches(2.2) if cu else Inches(2.6)  # cu 2.2: Lesson Learned 박스가 rev2 와 같은 위치 (2026-12-11).  2.6: 구현 방식 비교 세 줄을 글 바로 아래로 올림 (2026-12-11 사용자).  cu: Inspection 칸 세 항목이 박스 아래로 넘치지 않는 높이 (2026-12-08)
    star = "" if cu else "*"  # cu 는 설명 띠가 있어 각주 표시가 필요 없음
    cols = [("CD 추진 현황", [
                "**Align Fail 자동 대응 Agent** 개발 진행 (Recipe Tuning 연계), 현재 Offline 테스트 중",
                "**소형 VLM**(Vision Language Model) 기반 장비 컨트롤 (Computer-use" + star + ") 기능 구현"]),
            ("Thickness 추진 현황", [
                "**MI 장비군 중 자동화 완성도 가장 높음**: 의뢰부터 Recipe 생성까지 __ARC Pipeline__ 진행",
                "DL 기반 Align Fail 대응 Offline 테스트 중"]),
            ("Inspection 추진 현황", [
                "**DRB(Design Recipe Builder)**를 Tuning하는 방식으로 ARC 진행 중 (NAND Tech 1개 대상)",
                "DRB Tuning에 **Rule 기반 Computer-use**" + star + " 사용",
                "Recipe Setup AI 활용 __DB 구축 완료__ (RAG, 마이다스)"])]
    # 컬럼 아래쪽: 같은 단계를 장비군마다 다른 방식으로 구현했음을 보여 주는 비교 (값은 KPI 추진 방향 장의 그림과 같음)
    impl = [("화면 조작", ("소형 VLM", "Rule (PyAutoGUI)", "Rule (PyAutoGUI)")),
            ("자동화 범위", ("Align Fail 대응", "의뢰 ~ Recipe 생성", "DRB Tuning (1 Tech)")),
            ("셋업 지식 DB", ("없음", "없음", "RAG DB"))]
    for i, (head, items) in enumerate(cols):
        column(s, M + i * (cw + gap), COL_Y, cw, ch, head, items)
        if cu:
            continue
        x, w = col_x(i, 3, gap)
        lw = Inches(1.0)
        for k, (label, vals) in enumerate(impl):
            y = COL_Y + ch - Inches(0.72 - 0.26 * k)
            text(s, x, y, lw, Inches(0.22), [[(label, {"bold": True})]], size=NOTE, anchor=MSO_ANCHOR.MIDDLE)
            if vals[i] == "없음":
                mini(s, x + lw, y, w - lw, Inches(0.22), [vals[i]], fill=WHITE, fc=SUB, bold_first=False, line=LINE)
            else:
                mini(s, x + lw, y, w - lw, Inches(0.22), [vals[i]], fill=ORANGE if vals[i] == "RAG DB" else MIST,
                     fc=WHITE if vals[i] == "RAG DB" else INK, bold_first=vals[i] == "RAG DB")
    vg = Inches(0.08) if cu else Inches(0.12)  # cu: 세 칸, 설명 띠, Lesson Learned 가 본문 높이에 다 들도록 간격을 줄임
    ly = COL_Y + ch + vg
    if cu:  # Computer-use 설명: 정의 + 두 방식 (VLM 기반, Rule 기반)
        bh = Inches(0.58)
        lw = Inches(1.5)
        text(s, M + Inches(0.08), ly, lw, bh, [[("Computer-use", {"bold": True, "color": BLUE})]], size=NOTE,
             anchor=MSO_ANCHOR.MIDDLE)
        text(s, M + lw + Inches(0.1), ly, W - 2 * M - lw - Inches(0.1), bh, [
            runs_of("AI가 장비 화면을 보고 **마우스, 키보드, OS 프로세스를 직접 컨트롤** (장비 API 없이 Recipe 작업 가능)"),
            runs_of("**VLM 기반** (CD): 화면을 보고 판단, __유연함__   |   **Rule 기반** (Thickness, Inspection): 정해진 좌표와 순서, __정밀함__")],
            size=NOTE, gap=0.12, anchor=MSO_ANCHOR.MIDDLE)
        ly += bh + vg
    else:  # Computer-use 부연 설명: 추진 방식 비교 장에서 이 장으로 옮김 (2026-12-10 사용자). 용어가 처음 나오는 장
        text(s, M, ly - Inches(0.04), W - 2 * M, Inches(0.2), "* Computer-use: AI가 직접 마우스와 키보드, OS 프로세스를 컨트롤",
             size=NOTE, color=SUB, align=PP_ALIGN.RIGHT)
        ly += Inches(0.22)
    # Lesson Learned 는 컬럼 형태(【머리】 + 구분선)가 아니라 연회색 박스 (2026-12-10 사용자: 예전 박스 형태로)
    box(s, M, ly, W - 2 * M, SRC_BOTTOM - ly, fill=MIST)
    text(s, M + Inches(0.3), ly, W - 2 * M - Inches(0.6), SRC_BOTTOM - ly, [
        [("Lesson Learned", {"bold": True, "color": BLUE, "size": LV1})],
        runs_of("1. **단일 기술만으로 ARC 구현 어려움** (정밀 좌표 클릭, 셋업 절차, 결과 판단, 화면 조작마다 적합한 기술 상이)"),
        runs_of("2. Rule 기반 자동화, CV, ML/DL과 생성형 AI의 **역할 분담**(하이브리드 방식)으로 __단계별 자동화 연결__"),
        runs_of("3. 엔지니어의 노하우인 **Recipe 작업 방식을 지식 자산화 (DB)**해야 __생성형 AI 모델이 활용 가능__")],
        size=LV2, gap=0.3, anchor=MSO_ANCHOR.MIDDLE)


def s_assets():  # 업무 전략 1: Agent의 Recipe 작업 방식과 공통 과제
    s = slide("업무 전략 1: Recipe 작업 방식",
              "Recipe 작업은 **화면 조작**과 **외부 파일 편집** 두 방식, 공통 과제는 **공통 플랫폼**으로 해결")
    y0, nh = COL_Y, Inches(0.68)
    ax, aw = M, Inches(2.5)
    mx, mw = Inches(5.4), Inches(2.9)
    rx, rw = Inches(10.5), W - M - Inches(10.5)
    y1, y2 = y0, y0 + Inches(0.92)
    node(s, ax, y0, aw, Inches(1.6), "ARC Agent", "생성형 AI\n+ 최적화 소형 모델", fill=INK, fc=WHITE, size=17)
    node(s, mx, y1, mw, nh, "장비 화면", "API 없음, 마우스와 키보드로 조작")
    node(s, mx, y2, mw, nh, "Recipe 파일", "장비 밖에서 직접 편집")
    arrow(s, ax + aw + Inches(0.1), y1 + nh / 2, mx - Inches(0.1), y1 + nh / 2, "① 화면 조작 (Computer Use)", color=INK)
    arrow(s, ax + aw + Inches(0.1), y2 + nh / 2, mx - Inches(0.1), y2 + nh / 2, "② 외부 파일 편집", color=INK)
    node(s, rx, y0, rw, Inches(1.6), "Recipe 생성, 수정", "저장과 적용은\n엔지니어 승인", fill=ORANGE, fc=WHITE, size=16)
    arrow(s, mx + mw + Inches(0.1), y1 + nh / 2, rx - Inches(0.1), y1 + nh / 2, "공통 플랫폼의 기반", label_w=Inches(2.0))
    arrow(s, mx + mw + Inches(0.1), y2 + nh / 2, rx - Inches(0.1), y2 + nh / 2, "장비군별 도구", label_w=Inches(2.0))
    gap = Inches(0.6)
    cw = (W - 2 * M - gap) / 2
    cy, chh = Inches(3.8), Inches(2.88)  # 오른쪽 다섯 항목이 박스 안에 들도록 위로 0.1 올리고 늘림 (2026-12-08)
    column(s, M, cy, cw, chh, "Agent의 Recipe 작업 방식", [
               "**RAG**: 엔지니어의 Recipe 작업 방식을 모방하도록 __Context를 받을 수 있는 DB 구축__",
               "**Computer Use**: VLM(화면 판단), PyAutoGUI(키보드, 마우스 입력), Win32(창 단위 조작)를 조합해 구현",
               "**외부 파일 편집**: Recipe 생성, 수정 단계 간소화로 __ARC 최적화__",
               "**소형 모델**: ARC 작업에 __최적화된 소형 모델__ 도입 (효율적 GPU 자원 배분과 빠른 속도)"])
    column(s, M + cw + gap, cy, cw, chh, "공통 플랫폼 대상 공통 과제", [
               "엔지니어의 **Recipe 작업 화면을 추출**해 Agent가 활용할 수 있는 __지식으로 변환__",
               "장비군별 개별 진행 시 __같은 사이클 반복__ → **공통 플랫폼 필요**",
               "지식을 Agent가 실행할 수 있도록 **Workflow로 만드는 작업**",
               "**기술 부채 해소**: Vibe Coding 중 핵심 기술 사항을 정리하는 __문서 작업__ 필요",
               "**Agent의 마우스, 키보드 조작**, 최적화 소형 모델 운영"])

def s_why_not_llm():  # LLM 모델만으로는 안 되는 이유
    s = slide("별첨: LLM 모델만으로 안 되는 이유",
              "모델은 \"화면을 보고 다음 할 일을 판단\"하는 한 부분, 나머지는 **플랫폼**이 채워야 함")
    rows = [("항목", "모델만 쓸 때의 한계", "플랫폼이 채우는 것"),
            ("좌표 정밀도", "같은 화면도 질의마다 위치가 달라짐", "CV 정밀 좌표, OCR 결과 확인"),
            ("장비 지식(노하우)", "사내 계측 화면, 셋업 절차, 판정 기준을 모름", "녹화에서 뽑고 엔지니어가 승인한 절차"),
            ("성공/실패 여부", "조작 결과 자체 확인 불가, 실패 누락 시 오측정", "규칙 확인, 결과 검증, 불확실하면 멈춤"),
            ("진행 상태", "수십 번 조작 중 진행 위치 누락", "절차 상태, 체크포인트, 실행 로그"),
            ("화면 조작", "장비에 조작 API가 없음", "화면 캡처, 입력 실행기, 즉시 중단")]
    table(s, rows, M, COL_Y, [Inches(2.4), Inches(5.5), Emu(W - 2 * M - Inches(7.9))], size=14, row_h=Inches(0.55),
          bold_col0=True)
    note_line(s, Inches(5.65), "모델 교체", "최신 VLM은 __공통 평가 세트__로 측정 후 판단 부분만 교체, 모델 교체 후에도 규칙 확인과 결과 검증 유지")

def s_where():  # 별도 PC 대신 엔지니어 PC 설치형
    s = slide("업무 전략 2: 엔지니어 PC 설치",
              "별도 운영 PC 대신 **엔지니어 PC**에 공통 플랫폼 설치")
    two_col(s, "처음 계획: 별도 운영 PC", [
                "장비군, 엔지니어가 늘 때마다 **PC 추가 확보 절차** (자산 신청, 자리 확보 등)",
                "PC마다 __장비 접속 권한__ 별도 발급",
                "운영 PC **별도 관리**로 인한 부담",
                "__아무도 보지 않는 화면__에서 Agent 운영, 결과 확인 지연"],
            "변경: 엔지니어 PC에 설치형 공통 플랫폼", [
                "이미 사용 중인 PC에 **S/W 설치**하는 형태",
                "기존 계정과 접속 경로 그대로 사용, __사내 배포로 일괄 갱신__",
                "**엔지니어가 원할 때 Agent 실행**, 보는 화면에서 즉시 확인, 중단 (__Human on Command__)",
                "부작용: 입력 때만 Agent가 화면을 __일시 제어__ (몇 초)"],
            h=Inches(2.85))
    gap = Inches(0.6)
    cw = (W - 2 * M - gap) / 2
    dy, dh = Inches(5.45), Inches(0.95)
    my = dy + dh / 2
    sw, bw = Inches(1.0), Inches(1.95)
    ag = (cw - 2 * sw - bw) / 2  # 화살표 구간
    pad = Inches(0.08)
    # 처음 계획: 엔지니어 → 별도 운영 PC → 장비
    x = M
    node(s, x, dy, sw, dh, "엔지니어", "본인 PC", **IN_COL)
    arrow(s, x + sw + pad, my, x + sw + ag - pad, my, "확인 지연", label_w=ag, label_size=NOTE)
    node(s, x + sw + ag, dy, bw, dh, "별도 운영 PC", "Agent 실행\n아무도 보지 않는 화면", fill=GRAY, **IN_COL)
    arrow(s, x + sw + ag + bw + pad, my, x + cw - sw - pad, my, "조작", label_w=ag, label_size=NOTE)
    node(s, x + cw - sw, dy, sw, dh, "장비", **IN_COL)
    # 변경: 사내 서버 → 엔지니어 PC(Agent 설치) → 장비
    x = M + cw + gap
    node(s, x, dy, sw, dh, "사내 서버", "모델 판단", **IN_COL)
    arrow(s, x + sw + pad, my, x + sw + ag - pad, my, "판단", color=INK, label_w=ag, label_size=NOTE)
    node(s, x + sw + ag, dy, bw, dh, "엔지니어 PC", "Agent 설치\n보면서 실행, 즉시 중단", fill=INK, fc=WHITE, **IN_COL)
    arrow(s, x + sw + ag + bw + pad, my, x + cw - sw - pad, my, "조작", color=INK, label_w=ag, label_size=NOTE)
    node(s, x + cw - sw, dy, sw, dh, "장비", **IN_COL)

def s_team():  # TF 구성 (조직도)
    s = slide("TF 구성",
              "**공통 플랫폼 팀** 안에서 **개발 인력**과 **장비군 담당 엔지니어**가 함께 개발")
    top_w = Inches(6.4)
    tx = (W - top_w) / 2
    th = Inches(0.46)
    champ_y = COL_Y + th + Inches(0.16)
    box(s, tx, COL_Y, top_w, th, fill=INK)
    text(s, tx, COL_Y, top_w, th, "기반기술센터 AI/DT TF 담당", size=16, bold=True, color=WHITE,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    box(s, tx, champ_y, top_w, th, fill=SILVER)
    # 줄 전체가 <> 자동 주황이 되지 않게 검정으로 고정
    text(s, tx, champ_y, top_w, th, [[("ARC TF Champion", {"color": INK})]], size=16, bold=True,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    goal = lambda t: [[("2027-09 목표", {"bold": True, "color": ORANGE})], t]
    # 한 팀으로 그린다: 같은 사람은 한 번만 나온다. (머리말, 폭 비율, 구성원)
    groups = [("개발 3명: 기반기술전략 AX 파트", 0.36, [
                  ("백엔드\n(2명)", ["서버 개발/운영", "LLMOps", "녹화 DB 추출", "지식 자산화"]),
                  ("프론트엔드\n(1명)", ["설치형 에이전트", "대화형 서비스 구현", "Workflow 모니터링", "승인 화면"])]),
              ("R&D DMI 장비군 담당: 장비군마다 2명", 0.64, [
                  ("CD-SEM\n(1차, 2명)", goal("Align Fail 자동 대응 Agent 투입\nR3 CD-SEM 전체\n(현 26대)")),
                  ("Thickness\n(1차, 2명)", goal("Film 10 layer 이하 의뢰건 90% 이상 자동화")),
                  ("Inspection\n(1차, 2명)", goal("BF ARC 파이프라인 구축 및 RCP 최적화에 ARC 적용")),
                  ("다른 MI 장비군\n(2차, 각 2명)", ["상반기 인터뷰, Workflow 조사", "6월 베타 확인 후 7월 본격 참여"])])]
    gg = Inches(0.3)
    team_y, team_h = champ_y + th + Inches(0.14), Inches(0.42)
    gy = team_y + team_h + Inches(0.08)
    bw_g = Inches(0.12)
    def line(x0, y0, x1, y1):  # 연결선: 얇고 진한 회색
        ln = s.shapes.add_connector(1, x0, y0, x1, y1).line
        ln.color.rgb, ln.width = DARK, Pt(0.75)
    line(W / 2, COL_Y + th, W / 2, champ_y)
    line(W / 2, champ_y + th, W / 2, team_y)
    # 팀 머리줄 하나가 두 묶음을 덮는다
    box(s, M, team_y, W - 2 * M, team_h, fill=SILVER)
    text(s, M, team_y, W - 2 * M, team_h,
         [[("공통 플랫폼 팀: ", {"color": INK}), ("1차 9명", {"color": BLUE}),
           (" (개발 3명 + 장비군 담당 6명)", {"color": INK})]],
         size=16, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    gx = M
    for gi, (head, share, members) in enumerate(groups):
        gw = (W - 2 * M - gg) * share
        box(s, gx, gy, gw, Inches(0.36), fill=MIST, line=LINE)
        text(s, gx, gy, gw, Inches(0.36), head, size=13, bold=True, color=INK, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
        bw = (gw - (len(members) - 1) * bw_g) / len(members)
        for k, (name, lines) in enumerate(members):
            x, y = gx + k * (bw + bw_g), gy + Inches(0.44)
            dim = gi == 1 and k == 3  # 2차 준비 단계
            box(s, x, y, bw, Inches(1.85), fill=MIST if dim else WHITE, line=LINE)
            box(s, x, y, bw, Inches(0.06), fill=GRAY if dim else INK)
            text(s, x + Inches(0.06), y + Inches(0.12), bw - Inches(0.12), Inches(0.5), name.split("\n"), size=12, bold=True, gap=0,
                 align=PP_ALIGN.CENTER)
            text(s, x + Inches(0.06), y + Inches(0.72), bw - Inches(0.12), Inches(1.1), lines, size=12, color=INK,
                 align=PP_ALIGN.CENTER, spacing=1.0, gap=0.25)
        gx += gw + gg
    note_line(s, Inches(6.42), "운영", "**Weekly 미팅** (개발 노하우 공유, 진행사항 체크), **월간 AI/DT TF장 보고**, **분기 부문장님 보고**")

def s_kanban():  # 일정 칸반
    s = slide("2027 일정",
              "상반기 **플랫폼 베타**, 9월 **1차 장비군 목표**, 하반기 **영역 확장**")
    periods = ["2026-12", "2027 1분기", "2027 2분기", "2027 3분기", "2027 4분기"]
    lanes = [("1차 장비군\n목표", [["TF 승인", "녹화 DB 접근 확인"],
                             ["CD-SEM Align Fail 평가", "THK Recipe 자동화\n선정 및 평가", "Inspection DRB 평가"],
                             ["Pilot 운영"],  # 장비군별 목표는 9월 (2026-12-08, 6월에서 보수적으로 늦춤)
                             ["Pilot 운영", "★ 목표 달성 확인 (9월)", "요소 목록 반영", "2028~2029 수치 확정"], ["자동 운영 유지", "2차에 노하우 적용"]]),
             ("공통\n플랫폼", [["엔지니어 Recipe 작업\n녹화 DB 구축"], ["플랫폼 설계", "모델 서빙, 평가 세트", "Weekly 미팅 운영"],
                              ["녹화 추출, 라벨링", "RAG 구축, 베타 배포"], ["Workflow 초안, 승인", "입력 없는 제안 검증", "수정 내용 RAG 보완"],
                              ["2차 장비군 RAG 반영", "★ 목표 달성 확인"]]),
             ("영역 확장\n(2차)", [["2차 명단 지정"], ["인터뷰, Workflow 조사"], ["요구사항 보완"], ["Weekly 미팅 합류"], ["workflow 구현 및\n자동화 테스트"]])]
    lw = Inches(1.45)
    colw = (W - 2 * M - lw) / len(periods)
    hy = COL_Y - Inches(0.05)
    for j, p in enumerate(periods):
        x = M + lw + j * colw
        box(s, x + Inches(0.03), hy, colw - Inches(0.06), Inches(0.38), fill=SILVER)
        text(s, x, hy, colw, Inches(0.38), p, size=13, bold=True, color=INK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    card_h, card_g = Inches(0.29), Inches(0.04)
    pitch = card_h + card_g
    rows_of = lambda it: it.count("\n") + 1  # 두 줄 카드는 두 칸을 차지
    # 레인 높이는 가장 긴 열의 줄 수에 맞춘다
    lane_hs = [Inches(0.12) + max(sum(map(rows_of, items)) for items in cols_) * pitch for _, cols_ in lanes]
    y = hy + Inches(0.45)
    for li, ((name, cols_), lh) in enumerate(zip(lanes, lane_hs)):
        box(s, M, y, W - 2 * M, lh, fill=LANE[li])
        text(s, M + Inches(0.12), y, lw - Inches(0.2), lh, name.split("\n"), size=13, bold=True,
             anchor=MSO_ANCHOR.MIDDLE, spacing=1.0, gap=0)
        for j, items in enumerate(cols_):
            x = M + lw + j * colw + Inches(0.07)
            cy = y + Inches(0.08)
            for it in items:
                ch = rows_of(it) * pitch - card_g
                gate = it.startswith("★")
                box(s, x, cy, colw - Inches(0.14), ch, fill=ORANGE if gate else WHITE, line=None if gate else LINE)
                text(s, x + Inches(0.1), cy, colw - Inches(0.3), ch, it.split("\n"), size=12, bold=gate,
                     color=WHITE if gate else INK, anchor=MSO_ANCHOR.MIDDLE, spacing=1.0, gap=0)
                cy += ch + card_g
        y += lh + Inches(0.06)
    text(s, M, y + Inches(0.04), W - 2 * M, Inches(0.85),
         [[("6월 목표  ", {"bold": True, "color": BLUE})] + runs_of("공통 플랫폼 베타 배포 (1차 장비군 PC에서 무장애 운영)      ")
          + [("9월 목표  ", {"bold": True, "color": BLUE})] + runs_of("장비군별 목표 달성 (CD, THK, INS)"),
          [("12월 목표  ", {"bold": True, "color": BLUE})] + runs_of("단위 작업 목록 중 Agent가 엔지니어 개입 없이 수행에 성공한 비율 (목표값 확정 예정), 2차 장비군 합류"),
          [("2028 진입  ", {"bold": True, "color": BLUE})] + runs_of("12월 목표 달성과 화면 입력 안전 기준 충족")],
         size=12, color=SUB, spacing=1.0, gap=0.3)

def s_safety():  # 안전과 리스크
    s = slide("안전과 리스크",
              "위험 조작은 **엔지니어 승인**, 자동 운영은 **승인된 조작만**")
    two_col(s, "리스크", [
                "**오조작**: Agent의 Recipe Tuning 실패, 진행 정체 (같은 조작만 되풀이)",
                "**시스템 변경**: 장비 S/W, 화면이 바뀌면 기존 절차가 맞지 않음",
                "**방화벽 문제**: RCS, Radmin은 원칙상 SecureVDI 안에서 사용하게 되어 있음"],
            "대응", [
                "위험 조작, 저장 전 __엔지니어 승인__, 즉시 중단 수단, 자동 전환은 장비별 승인",
                "1차 자동 운영은 __장비군별 승인 범위__ 안에서만",
                "화면, 절차가 바뀌면 이전 검증 결과를 쓰지 않고 __재검증__",
                "RCS, Radmin을 SecureVDI를 통하지 않고 바로 사용할 수 있는지 __정책 확인__",
                "CD-SEM은 SecureVDI를 통하지 않고 사용 중"],
            h=Inches(3.65))
    if REV2:  # BP사 협업 검토, 확장성 장의 답변이 리스크에 더하는 것
        note_line(s, Inches(5.95), "협업 보안", "RCS 업체 협업 시 장비 화면과 녹화 영상 접근은 **보안 절차** 적용")
        note_line(s, Inches(6.33), "확장 시", "공정 Recipe 오류는 Wafer에 직접 영향, 승인, 즉시 중단, 허용 조작 기준을 __공정 장비용으로 따로 검토__")

def s_decision():  # 결정 필요 사항
    s = slide("결정 필요 사항",
              "**ARC TF 구성**(조직도) 승인, **2027-01** 운영 시작")
    two_col(s, "12월 결정 필요 사항: TF 구성 승인", [
                "**2027-01~12 ARC TF 운영 승인** (1차, 2차 명단 함께 지정)",
                "**1차 CD-SEM, Thickness, Inspection 담당 지정**: 장비군마다 2명 (6명)",
                "**개발 인력 3명 지정**: 백엔드 2, 프론트엔드 1. 기반기술전략 AX 파트",
                "**2차 다른 MI 장비군 담당 지정**: 장비군마다 2명, __6월 베타 확인 후 7월 본격 참여__"],
            "필요 자원", [
                "2027-01 전: 공통 프로젝트를 위한 **HCP 환경 및 자원** (현 H200 2장, 2027 하반기 4장 이상 확보)",
                "2027-01 전: **RCS 녹화 스토리지 접근** 여부 확인, 영상 적재를 위한 **별도 스토리지 DB** 확보"],
            h=Inches(3.4))
    fy = Inches(4.05)  # 글 바로 아래, rev2 메모 줄(5.3~) 위. 아래쪽 전체를 0.35~0.4 올림 (2026-12-11 사용자: 확정 예정 줄이 너무 아래)
    x, w = col_x(0)
    fig_units(s, x, fy, w, "TF 인력 구성: 1차 9명 (개발 3명 + 장비군 담당 6명)", [
        ("개발 3명 (AX 파트)", [("백엔드 2", 2, SILVER, INK, None), ("프론트 1", 1, SILVER, INK, None)]),
        ("1차 장비군 담당 6명", [("CD-SEM 2", 2, INK, WHITE, None), ("Thickness 2", 2, INK, WHITE, None), ("Inspection 2", 2, INK, WHITE, None)])])
    text(s, x, fy + Inches(0.86), w, Inches(0.2), "2차: 다른 MI 장비군마다 2명, 6월 베타 확인 후 7월 본격 참여", size=NOTE, color=SUB)
    x, w = col_x(1)
    fig_bars(s, x, fy, w, "HCP GPU 자원 (H200)", [("현재", 2, "2장", False), ("2027 하반기", 4, "4장 이상", True)], Inches(0.7))
    if REV2:  # 점검 시점은 승인의 위험을 줄이는 장치, R&D DMI 합의는 조직도 승인의 전제
        note_line(s, Inches(5.3), "단계 점검", "**2027-06, 09, 12**에 성공 기준으로 점검, 미달 시 __보완, 축소, 중단__ 가운데 하나를 월간 보고에서 승인")
        note_line(s, Inches(5.65), "승인 전 확인", "장비군 담당 **멤버 확정** 및 **개인 과제화 합의** 명시")
        note_line(s, Inches(6.0), "확정 예정", "2차 장비군명, 성공 기준 목표값, RCS 업체 협업 범위 등은 별첨(확정 예정 사항)")

# ---------- 공통 플랫폼 구조 (07 기술 설계 요약) ----------
def flow(s, items, y, h=Inches(1.1), fills=None, head_size=15, body_size=11):
    """가로 흐름 상자: items = [(제목, 설명)], 상자 사이에 화살표."""
    n = len(items)
    gap = Inches(0.3)
    fw = (W - 2 * M - gap * (n - 1)) / n
    for i, (h_, b_) in enumerate(items):
        x = M + i * (fw + gap)
        fill, fc = (fills[i] if fills else (MIST, INK))
        box(s, x, y, fw, h, fill=fill, line=LINE if fill == WHITE else None)
        if fill == WHITE:  # 흰 박스는 밝은 회색 머리줄 (TF 구성 장과 같은 모양)
            box(s, x, y, fw, Inches(0.55), fill=SILVER)
        text(s, x + Inches(0.08), y + Inches(0.1), fw - Inches(0.16), Inches(0.45), h_, size=head_size, bold=True,
             color=fc, align=PP_ALIGN.CENTER, spacing=1.0)
        text(s, x + Inches(0.08), y + Inches(0.55 if fill != WHITE else 0.68), fw - Inches(0.16), h - Inches(0.6), b_.split("\n"), size=body_size,
             color=fc, align=PP_ALIGN.CENTER, spacing=1.0, gap=0)
        if i < n - 1:
            a = s.shapes.add_shape(MSO_SHAPE.CHEVRON, x + fw + gap / 2 - Inches(0.08), y + h / 2 - Inches(0.15),
                                   Inches(0.16), Inches(0.3))
            a.fill.solid(); a.fill.fore_color.rgb = GRAY; a.line.fill.background(); a.shadow.inherit = False


def s_platform(merged=False):  # 공통 플랫폼 구조. merged=True(exec)는 업무 전략 1, 2 의 내용(소형 모델, 외부 파일 편집)을 합침
    s = slide("핵심 개발 방향",
              "**Computer Use** 기반 **RAG Workflow 순환** 플랫폼")
    flow(s, [("① 녹화 추출, 라벨링", "- 녹화 DB에서 작업 내용 추출\n- 현업 엔지니어가 라벨링"),
             ("② RAG 저장", "- Recipe 셋업 지식 DB\n- 절차, 노하우, 결정 지점 저장"),
             ("③ Workflow 생성, 실행", "- RAG로 Workflow 초안 생성\n- 승인 버전만 Agent가 실행"),
             ("④ 준수 확인, 수정", "- Workflow를 지키는지 확인\n- 틀리면 엔지니어가 개입, 수정")],
         COL_Y, h=Inches(1.3), fills=[(WHITE, INK)] * 4, head_size=16, body_size=13)
    fgap = Inches(0.3)
    fw = (W - 2 * M - fgap * 3) / 4
    c2, c4 = M + (fw + fgap) + fw / 2, M + 3 * (fw + fgap) + fw / 2
    fb, ry = COL_Y + Inches(1.3), COL_Y + Inches(1.5)
    arrow(s, c4, fb, c4, ry, color=ORANGE, head=False)
    arrow(s, c4, ry, c2, ry, color=ORANGE, head=False)
    arrow(s, c2, ry, c2, fb + Inches(0.03), color=ORANGE)
    text(s, M, COL_Y + Inches(1.64), W - 2 * M, Inches(0.36),
         [[("순환  ", {"bold": True})] + runs_of("④의 엔지니어 수정 내용은 __검토, 승인 후 새 버전으로 ②RAG에 저장__, 다음 Workflow에 반영")], size=14, color=BLUE,
         align=PP_ALIGN.CENTER)
    gap = Inches(0.6)
    cw = (W - 2 * M - gap) / 2
    cy, chh = Inches(4.25), Inches(2.15)  # 현업 엔지니어 역할 네 항목이 들어가는 높이, 아래 '플랫폼의 역할' 줄과는 0.1 띄움
    column(s, M, cy, cw, chh, "공통 플랫폼 팀 역할", [
               "녹화 내용을 추출해 **Workflow로 변환** (**지식 자산화**), AI 활용 DB로 저장 (**RAG**)",
               "**Computer Use** 실행 엔진 개발"]
           + (["**최적화 소형 모델** 발굴 및 운영"] if merged else []))  # UI/UX 개발은 실행 엔진에 포함되어 뺌 (2026-12-02)
    column(s, M + cw + gap, cy, cw, chh, "현업 엔지니어 역할", [
               "추출 내용 **라벨링**, Workflow 검토와 승인",
               "Agent 실행 중 __개입, 수정__",
               "실전 사용 후 **개발자에게 피드백** → 플랫폼에 반영"]
           + (["외부에서 **Recipe를 편집**할 수 있는 도구 제작"] if merged else []))
    note_line(s, Inches(6.5), "플랫폼의 역할", "2027 지식 자산화 (작업 녹화, Workflow 구축)  →  2028 보조 (반복 입력 대행)  →  2029 자율 (Agent가 셋업 진행)")


def s_offline():  # Offline 파이프라인 (team)
    s = slide("Offline 지식화",
              "녹화에서 승인된 절차까지 **6단계**, AI 추출물은 **검토할 절차 초안**")
    flow(s, [("전처리", "1~2fps 탐색\n원본 프레임 보존"), ("변화 감지", "조작 영역만\n전후 화면, OCR"),
             ("의미 행동", "관찰 사실과\n추정 행동 분리"), ("의미 단계", "시작, 완료\n조건으로 묶음"),
             ("시연 정렬", "공통 경로와\n분기 후보"), ("분기 승인", "담당 엔지니어\n승인")],
         COL_Y, fills=[(MIST, INK)] * 5 + [(INK, WHITE)])
    two_col(s, "자동으로 하는 것", [
                "변화 구간 검출, 전후 화면 묶음 (라이브 영역, 커서, 시계 제외)",
                "VLM의 **관찰 사실 / 추정 행동 / 불확실 항목** 분리 기록",
                "여러 녹화 정렬로 분기 후보 제시",
                "VLM confidence 숫자는 __실행 승인 기준으로 쓰지 않음__"],
            "사람이 정하는 것", [
                "**화면 영역 지도** (라이브 영역, 조작 영역)",
                "의미 단계 경계 검토",
                "__분기 조건 승인__: 영상 하나나 빈도만으로 확정하지 않음",
                "미관찰 구간(키 입력, 뷰어 밖 팝업)은 추정으로 메우지 않음"],
            y=Inches(3.45), h=Inches(3.0))


def s_online():  # Online 실행 루프와 3단 분리 (team)
    s = slide("Online 실행",
              "LLM은 **제안만**, 서버가 **규칙으로 다시 확인**, 실행은 **조작 단위 1개씩**")
    flow(s, [("관찰", "화면, 장비 확인"), ("상태 인식", "현재 단계"), ("검색, 판단", "호환 시연 최대 3건\n없으면 검토 요청"),
             ("규칙 확인", "권한, 분기, 인자"), ("실행", "조작 단위 1개"), ("검증", "사후조건\n체크포인트")],
         COL_Y, fills=[(MIST, INK)] * 3 + [(INK, WHITE), (MIST, INK), (MIST, INK)])
    rows = [("역할", "하는 일", "하지 않는 일"),
            ("판단 (LLM)", "다음 분기, 조작 단위, 근거 제안", "직접 조작, 사전조건 충족 선언"),
            ("규칙 확인 (서버)", "권한, 허용 분기, 인자, 값과 단위, 절차 버전 재확인, 규칙 위반 시 실행 차단", "판단"),
            ("실행 (PC)", "입력 직전 대상 창, 화면 최신 여부, 세션 잠김, 승인 유효기간 재검사 후 조작 1개 실행", "임의 메뉴 탐색, 추가 수정")]
    table(s, rows, M, Inches(3.45), [Inches(2.6), Inches(6.0), Emu(W - 2 * M - Inches(8.6))], size=13, row_h=Inches(0.5),
          bold_col0=True)
    note_line(s, Inches(5.65), "중단", "모름, 불일치, 시간 초과 → 멈추고 엔지니어 검토 / 통신 단절 시 재시도보다 __실제 결과 조회__ 먼저")
    note_line(s, Inches(6.1), "입력", "승인 절차서는 신뢰 저장소에서 ID, 버전으로만 조회 / 화면 글자, 검색 문서는 **데이터로만** 취급")


def s_gates():  # 안전 관문 (team)
    s = slide("안전 관문",
              "**실행 전, 사본 저장, 운영 적용**을 나눠 확인")
    rows = [("관문", "시점", "확인할 것"),
            ("G1", "실행 전", "장비, 세션, 권한, 버전 확인 / 원본 백업 / 변경 대상과 범위 확정"),
            ("G2", "작업용 사본 수정, 저장", "허용 필드, 값, 단위 확인 / 범위 밖 변경 차단 / 저장 직전 담당 엔지니어 승인 / 저장 후 다시 읽어 차이 확인"),
            ("G3", "운영 적용", "담당 엔지니어가 백업, 차이, 검증 증거를 보고 별도 작업으로 승인")]
    table(s, rows, M, COL_Y, [Inches(1.3), Inches(3.0), Emu(W - 2 * M - Inches(4.3))], size=15, row_h=Inches(0.6),
          bold_col0=True)
    two_col(s, "즉시 중단", [
                "장비 불일치, **미승인 분기**",
                "상태 불명, 금지 필드 변경",
                "__검증 실패__"],
            "기본 정책", [
                "**덮어쓰기 금지, 적용 금지**",
                "같은 요청 재실행 시 사본, 저장 중복 없음 (요청 ID 연결)",
                "감사 기록: 요청, 규칙 버전, 전후 증거, 차이, 승인자"],
            y=Inches(4.75), h=Inches(1.9))


def s_eval():  # 평가 지표 (team)
    s = slide("평가 방법",
              "**미사용 시연**으로 판단을 먼저 평가, 관문 수치는 **시범 실측 후 2027-03 말 합의**")
    rows = [("지표", "정의", "쓰는 관문"),
            ("단계 추출 F1", "담당 엔지니어 정답 대비 단계 정밀도와 재현율의 조화평균", "2027-12"),
            ("상태, 분기 정확도", "맞힌 상태, 분기 / 평가한 상태, 분기 (따로 집계)", "2027-12, 2028 진입"),
            ("미승인 행동 제안률", "미승인 행동 제안 / 전체 제안", "2028 진입"),
            ("안전 중단률, 자동 결정률", "모르는 상황 중 안전 중단 / 전체 중 자동 결정", "2028, 2029"),
            ("검증된 작업 성공률", "사후조건과 정확한 차이 통과 / 시도 작업 (감독하 실장비)", "2028 보조"),
            ("소요 시간, 사람 투입", "관찰부터 검증까지 p50, p95 / 검토 시간, 개입 횟수", "2028, 2029")]
    table(s, rows, M, COL_Y, [Inches(3.2), Inches(6.4), Emu(W - 2 * M - Inches(9.6))], size=13, row_h=Inches(0.48),
          bold_col0=True, shade=lambda r: r[2].startswith("2027"))
    note_line(s, Inches(5.65), "누수 방지", "같은 작업, 파생 영상은 한쪽에만. 시점 t 평가에는 __t 이전 관찰만__, 정답 경로는 평가자만")
    note_line(s, Inches(6.1), "검증 순서", "녹화본 평가 → **입력 없는 Shadow** → 감독하 실장비 (격리 GUI 환경 대체)")


def s_stack():  # 구현 형태와 기술 스택 (team)
    s = slide("구현 형태",
              "**엔지니어 PC 설치형 에이전트** + **서버 웹앱**, 양쪽 Python (설계안, 실측 후 확정)")
    rows = [("구성 요소", "위치", "언어, 프레임워크"),
            ("화면 캡처, 변화 감지", "엔지니어 PC", "Python + WGC 창 캡처"),
            ("입력 실행, 즉시 중단", "엔지니어 PC", "Python + ctypes SendInput, pywin32 창 관리"),
            ("상태, 제어권 인계 화면", "엔지니어 PC", "트레이 아이콘 + localhost 페이지"),
            ("VLM 판단, 규칙 확인", "기존 서버", "Python + 기존 Flask"),
            ("승인 화면, 절차서 검토", "서버 + 브라우저", "Vue 3 + Flask API"),
            ("배포", "엔지니어 PC", "PyInstaller + 회사 서명 + 사내 배포")]
    table(s, rows, M, COL_Y, [Inches(3.6), Inches(2.6), Emu(W - 2 * M - Inches(6.2))], size=13,
          row_h=Inches(0.42), bold_col0=True, shade=lambda r: r[1] == "엔지니어 PC")
    note_line(s, Inches(5.4), "제어권 인계", "알림 → 엔지니어가 넘겨줌 → 대상 창 확인 → 짧은 입력 → 결과 확인 → 반환. __엔지니어 조작 시 즉시 중단__")
    note_line(s, Inches(5.85), "보류", "C#/.NET은 Python 캡처의 PC 자원 한도 초과 시 대안, Electron 및 Tauri 미채택")
    note_line(s, Inches(6.3), "실측", "입력 중단 신뢰성(선발대 장비군), PC 자원, 회사 보안 프로그램 아래 설치와 롤백")


# ---------- 최고 임원용 ----------
def s_exec_roadmap(second_line=False):  # second_line=True(rev2 본 장표): 연도별 대상 장비 장 대신 2차 장비군 한 줄
    s = slide("개발 로드맵",
              "2027 **지식 자산화**, 2028 **보조**, 2029 **자율**로 단계별 확대")
    fh = Inches(1.2) if second_line else Inches(1.5)  # 한 줄을 더 넣는 만큼 흐름 상자를 줄임
    flow(s, [("2027 상반기", "1차 장비군 투입\n플랫폼 베타"), ("2027 하반기", "1차 장비군 목표 (9월)\n2차 장비군 합류\n지식 자산화"),
             ("2028 보조", "반복 입력 대행"), ("2029 자율", "Agent가\n셋업 진행")],
         COL_Y, h=fh, fills=[(WHITE, INK)] * 3 + [(INK, WHITE)],
         head_size=20, body_size=15)
    rows = [("시기", "주요 내용", "목표"),
            ("2027 상반기", "1차 장비군 평가와 Pilot 운영, 엔지니어 Recipe 작업 녹화 DB 구축", "플랫폼 베타 배포 (6월)"),
            ("2027 하반기", "2차 장비군 Weekly 미팅 합류, workflow 구현 및 자동화 테스트", "1차 장비군 목표 달성 (9월), 단위 작업 Agent 수행 성공 비율" if REV2 else "1차 장비군 목표 달성 (9월), 단위 작업 Agent 수행 성공 비율 (목표값 확정 예정)"),
            ("2028", "보조: 엔지니어 앞에서 반복 입력 대행", "Agent 개입 범위 확대, 셋업 시간 단축 (목표값 2027-07 확정)" if REV2 else "자동화 비율(Agent 개입 범위) 확대, 엔지니어의 다른 업무 병행 (목표값 2027-07 확정)"),
            ("2029", "자율: Agent가 셋업 진행", "1차 장비군 ARC 적용 비율 90% 이상")]
    table(s, rows, M, COL_Y + fh + Inches(0.14), [Inches(1.9), Inches(6.0), Emu(W - 2 * M - Inches(7.9))], size=14, row_h=Inches(0.45),
          bold_col0=True, border=True, col0_color=INK)
    if second_line:
        note_line(s, Inches(5.95), "2차 장비군", "2026-12 지정, **2027-07 합류**. 순서 기준은 월 의뢰 건수, 건당 셋업 시간, 1차 장비군과 접속 경로가 비슷한 정도")
    if REV2:  # 2차 장비군, 확장성은 연도별 대상 장비, 확장성 장에서 답함. 성공 기준은 다음 장
        note_line(s, Inches(6.2), "점검", "2027-06, 09, 12에 성공 기준으로 점검 (다음 장). 2차 장비군과 공정 장비 확장은 연도별 대상 장비, 확장성 장")
    else:
        note_line(s, Inches(6.25 if second_line else 6.2), "확장성", "**화면만으로 조작**(API 불필요), 장비별 코드 없이 장비군을 추가하는 구조로 설계. __2차 장비군 합류 결과(2027-12 확인)로 검증__ 후 공정 장비 확장 검토")
    note_line(s, Inches(6.55), "측정", "ARC 적용 비율 = ARC 적용 Recipe 수 / 의뢰 Recipe 수 (장비군별 대상 Recipe 기준, 재작업 기준 충족 건만 집계)")


# ---------- 팀장 피드백 반영 (2026-11-23): 01 기획안의 같은 이름 절을 요약 ----------
def s_why():  # 왜 해야 하는가 (01 1장: 문제, 이 과제를 해야 하는 이유)
    # rev2: 질문형 제목을 쓰지 않음 (2026-12-01 카운슬)
    # 2026-12-01 사용자 수정: 머리줄을 현재 상황 / 대응 방안 (ARC TF) 로, "1명이 2~3명분" 추정 수치는 뺌 (정량화가 어려움, s_quant 참고)
    s = slide("ARC TF 추진 필요성" if REV2 else "왜 해야 하는가",
              "장비군별로 독자 진행하던 ARC를 **공통 플랫폼으로 통합**해 **Recipe 셋업 작업 시간** 단축" if REV2 else
              "각자 추진 중인 ARC의 **중복을 없애고 노하우를 합쳐** **Recipe 업무 시간**을 줄여야 함")
    two_col(s, "현재 상황", [
                # 2026-12-10 사용자 수정: 문구 교체. 밑줄은 문장마다 긋지 않고 컬럼의 핵심 한 곳에만
                "**Recipe Setup**: 엔지니어가 RCS / Radmin을 통해 장비 매뉴얼 조정, 최적화를 위한 재조정 작업 수반",
                "**암묵지 개인화**: 담당자 교체 시 특정 Step에 대한 Recipe Setup 노하우 소실, 작업자마다 다른 Recipe Setup 품질",
                "**장비군별 각자 ARC 추진**: 화면 조작, AI 모델 평가 및 운영, Workflow 작성을 __장비군마다 반복__",
                "**업무 환경 개선**: Data 분석, 장비 관리 고도화에 쓸 시간 부족"],
            "대응 방안 (ARC TF)", [
                "**지식 자산화**: 엔지니어의 Recipe 셋업 노하우를 DB로 저장",
                "**중복 개발 제거**: 공통 플랫폼 하나로 장비군 공동 대응",
                "**지금 시작 필요**: 지식 자산화가 선행되어야 AI Agent의 Recipe 생성 가능",
                # 2026-12-02 사용자 수정: 최종 목표이므로 맨 아래에 두고 줄 전체를 굵게
                "**Recipe 셋업 업무 간소화: Recipe 반복 작업을 AI Agent가 대신해 업무 생산성 개선, 셋업 투입 시간을** **__Data 분석과 장비 관리 고도화로 전환__**"],
            h=Inches(2.4))
    fy = Inches(4.5)  # 글(왼쪽 7줄) 바로 아래로 붙임 (2026-12-10 사용자: 글과 그림 사이 빈 공간 축소). 그림 아래 끝 6.2, 피드백 deck 의 '논의' 줄 자리는 비움
    for i, fig in enumerate((fig_silos, fig_shared)):
        x, w = col_x(i)
        fig(s, x, fy, w)


def s_why_tf():  # 추진 방식 비교 (01 5장: 추진 방식 비교, BP사 협업 검토)
    s = slide("추진 방식 비교" if REV2 else "추진 방식 비교: 왜 TF인가",
              "**추진 동력**, **현업 과제 인정**, **두 조직을 잇는 보고 라인**을 위해 TF 필요")
    rows = [("추진 방식", "장점", "한계"),
            ("장비군별 각자 추진 (현재)", "승인 절차 불필요", "화면 조작, AI 모델 평가 및 운영, Workflow 작성을 장비군마다 반복 개발. 노하우 공유 안 됨. 개발 가능한 담당자가 있는 장비군만 진행"),
            ("AX 파트 과제 + 현업 협조 요청", "조직 변경 없음", "현업이 투자한 시간을 인정받지 못함. 본인 과제에 없어 참여 동력 없음"),
            ("BP사 협업", "장비 API 활용 가능, 내부 인력 부담 감소", "BP사 일정, 계약, 협의만큼 개발 속도 저하. 합류는 장비군별 선택, 그 밖의 장비군은 Computer-use" + ("" if REV2 else "*") + " 기반으로 진행"),
            ("ARC TF (제안)", "추진 동력, 현업 과제 인정, 두 조직 보고 라인", "공통 플랫폼의 효용성 미입증 시 지속 추진 어려움. 2027-12에 2028 운영 형태 판단")]
    table(s, rows, M, COL_Y, [Inches(3.1), Inches(3.3), Emu(W - 2 * M - Inches(6.4))], size=13, row_h=Inches(0.62 if REV2 else 0.52),
          bold_col0=True, shade=lambda r: r[0].startswith("ARC TF"), border=True)
    # 부연 설명은 표 아래 오른쪽 구석에 작은 글자로 (2026-12-01 사용자 지시). rev2 는 앞 장(2026 ARC 추진 현황)으로 옮김 (2026-12-10 사용자)
    if not REV2:
        text(s, M, COL_Y + Inches(0.52 * 5 + 0.04), W - 2 * M, Inches(0.22),
             "* Computer-use: AI가 직접 마우스와 키보드, OS 프로세스를 컨트롤", size=NOTE, color=SUB, align=PP_ALIGN.RIGHT)
    if REV2:  # BP 협업은 다음 장(BP사 협업 검토)에서 답함. R&D DMI 합의 줄은 뺌 (2026-12-01 사용자 지시, 결정 필요 사항 장에만 둠)
        note_line(s, Inches(5.6), "TF 운영", "2027-01~12 운영, 참여 시간은 탄력적으로 운영, 현업 엔지니어의 TF 참여를 __본인 과제로 인정__")
        return
    note_line(s, Inches(5.45), "BP 협업", "**RCS 업체**와는 __녹화 DB 접근 경로__ 협업 검토")
    note_line(s, Inches(5.83), "TF 운영", "2027-01~12 운영, 참여 시간은 탄력적으로 운영, 현업 엔지니어의 TF 참여를 __본인 과제로 인정__")


def s_bp():  # BP사 협업 검토 상세 (team)
    s = slide("BP사 협업 검토",
              "BP사 협업은 **장비군별 선택**, 협업 시 **개발 속도 저하** 고려")
    # 2026-12-07: BP사와 개발하는 장비군이 있음을 확인. "BP사가 움직일 인센티브 없음" 단정을 빼고 장비군별 선택으로 바꿈
    rows = [("방법", "BP사가 하는 일", "판단"),
            ("장비 API* 제어", "장비를 외부에서 조작할 수 있는 API 개발과 제공", "BP사가 합류하는 장비군은 API 활용 가능. 그 밖의 장비군은 Computer-use로 진행"),
            ("Recipe 정보 API", "Recipe 정보를 외부로 내보내는 API 제공", "장비군별 BP사 협의 결과에 따름. 협의, 계약 기간만큼 착수 지연"),
            ("DB 접근 권한", "장비 DB를 외부에서 읽을 수 있는 권한 제공", "IP 보호 문제로 접근 범위 제한 가능성"),
            ("RCS 업체 협업", "녹화 DB 접근 경로 제공", "DB 직접 접근은 확인 전. 로컬 PC로 내려받는 headless 다운로드는 구현 완료")]
    table(s, rows, M, COL_Y, [Inches(2.4), Inches(4.9), Emu(W - 2 * M - Inches(7.3))], size=13, row_h=Inches(0.48),
          bold_col0=True, shade=lambda r: r[0].startswith("RCS"), border=True)
    # API 부연 설명은 표 아래 오른쪽 구석에 작은 글자로 (2026-12-02 사용자 지시)
    text(s, M, COL_Y + Inches(0.48 * 5 + 0.02), W - 2 * M, Inches(0.2),
         "* API (Application Programming Interface): 장비의 기능과 데이터를 외부 프로그램이 호출할 수 있게 열어 둔 연결 통로", size=NOTE, color=SUB, align=PP_ALIGN.RIGHT)
    ly = Inches(4.7)
    section(s, M, ly, W - 2 * M, "BP사 협업 시 고려 사항")
    text(s, M + Inches(0.08), ly + HEAD_H + Inches(0.1), W - 2 * M - Inches(0.16), Inches(1.0), [
        runs_of("1. **개발 속도 저하**: BP사 일정, 계약, 요구사항 협의만큼 __개발 주기 증가__"),
        runs_of("2. **요구사항을 미리 명세하기 어려움**: 무엇을 자동화할지는 현업 엔지니어와 반복하며 정해짐. BP사를 거치면 반복이 느려짐"),
        runs_of("3. 셋업 노하우와 결과물은 __사내에 남겨야 하는 자산__, 장비 화면과 녹화 영상 접근은 **보안 절차** 필요")],
        size=LV2, gap=0.3)
    if REV2:
        note_line(s, Inches(6.35), "진행 현황", "녹화 영상을 __로컬 PC로 내려받는 기능 구현 완료__ (headless), 스토리지 DB 직접 접근은 확인 전 (별첨: 확정 예정 사항)")


def s_engineer_role():  # 현업 엔지니어의 참여 방법 (team, 01 6장)
    # 2026-12-01 사용자 수정: "필요한 지식" 컬럼(값이 반복됨)과 "지원" 줄을 뺌. 검증은 2027 상반기
    s = slide("현업 엔지니어의 참여 방법",
              "**평소 진행 작업과 판단**을 DB에 적재, Workflow 초안은 AI가 작성하고 엔지니어는 **검토와 수정**")
    rows = [("하는 일", "방법"),
            ("작업 녹화", "RCS 작업 화면 추출 또는 녹화 프로그램 운영"),
            ("라벨링", "AI가 나눈 작업 단계에 이름을 붙이고 틀린 곳을 고침"),
            ("결정 지점 답변", "\"왜 여기서 이렇게 했는지\" 묻는 질문에 답함"),
            ("Workflow 검토와 승인", "절차서를 읽고 맞는지 점검"),
            ("실행 중 개입과 수정", "Agent가 틀리면 멈추고 고침. 고친 내용은 지식 DB에 다시 저장")]
    table(s, rows, M, COL_Y, [Inches(3.4), Emu(W - 2 * M - Inches(3.4))], size=15, row_h=Inches(0.58),
          bold_col0=True, border=True)
    note_line(s, Inches(5.85), "비유", "후임에게 **인수인계서**를 쓰는 일과 같음. 코드 작성은 공동으로 진행하되 **AX 파트가 주도**")
    note_line(s, Inches(6.25), "검증", "2027년 상반기: 장비 담당 엔지니어가 Workflow를 라벨링, __건당 라벨링 소요 시간 측정__ (대상 엔지니어와 녹화 건은 담당자 확인 필요)")


def s_equip(backup=False):  # 연도별 대상 장비 (01 4장). backup=True 는 rev2 의 별첨
    if REV2:  # 2026-12-01 카운슬: 같은 문구가 되풀이되는 1차 3행을 한 행으로 묶어 본 장표에 둠. 90% 는 목표라고 적고 강조하지 않음
        s = slide("연도별 대상 장비",
                  "1차 장비군은 2029 ARC 적용 90% 이상 목표, 2차 장비군은 **2027 하반기 합류 후 목표 확정**")
        rows = [("장비군", "2027 상반기 (1차 목표 9월)", "2027 하반기", "2028", "2029"),  # 목표 시점 9월 (2026-12-08). 칸 안에 줄을 더하면 표가 아래 메모를 덮음
                ("1차: CD-SEM, Thickness, Inspection",
                 "CD-SEM: Align Fail Agent 투입 (R3 CD-SEM 전체, 현 26대)\nThickness: Film 10 layer 이하 의뢰건 90% 이상 자동화\nInspection: BF ARC 파이프라인 구축 및 RCP 최적화에 ARC 적용",
                 "셋업 절차 지식 자산화", "보조: 반복 입력 대행", "자율: ARC 적용 90% 이상 (목표)"),
                ("2차 (담당자 확인 필요)", "인터뷰, Workflow 조사, 작업 녹화", "7월 Weekly 미팅 합류, Workflow 구현과 자동화 테스트", "합류 후 확정", "합류 후 확정"),
                ("공정 장비 (확장 검토)", "없음", "2차 합류 결과로 확장 구조 검증 (12월 확인)", "검증 결과를 본 뒤 검토", "검증 결과를 본 뒤 검토")]
        # 행 높이: 머리줄은 낮게, 1차 행은 여섯 줄(R3 CD-SEM 전체 문구로 CD-SEM 줄이 두 줄)이 들어가게 (2026-12-08).
        # 같은 높이 0.8 로 두면 1차 행이 늘어나 표가 바깥선과 아래 메모를 넘음
        widths = [Inches(2.4), Inches(4.0), Inches(2.6), Inches(1.6), Emu(W - 2 * M - Inches(10.6))]
        hs = [Inches(0.4), Inches(1.3), Inches(0.8), Inches(0.8)]
        t = table(s, rows, M, COL_Y, widths, size=12, row_h=Inches(0.8), bold_col0=True, col0_color=INK)
        for r, hh in zip(t.rows, hs):
            r.height = hh
            for c in r.cells:
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
        o = box(s, M, COL_Y, sum(widths, Inches(0)), sum(hs, Inches(0)), fill=WHITE, line=INK)  # 표 바깥선
        o.fill.background(); o.line.width = Pt(1.25)
        note_line(s, Inches(5.5), "2차 순서 기준", "월 의뢰 건수, 건당 셋업 시간, 1차 장비군과 접속 경로가 비슷한 정도")
        note_line(s, Inches(5.9), "2차 명단", "2026-12에 1차와 함께 지정, 목표는 합류 후 기준선 측정(2027-08)으로 확정")
        note_line(s, Inches(6.3), "2029 목표", "ARC 적용 90% 이상은 지향점, 2028~2029 목표 수치는 기준선 측정 후 __2027-07 확정__")
        return
    s = slide(("별첨: " if backup else "") + "연도별 대상 장비",
              "1차 장비군은 **2029 ARC 적용 90% 이상**, 2차 장비군은 **2027 하반기 합류** 후 목표 확정")
    rows = [("장비군", "2027 상반기", "2027 하반기", "2028", "2029"),
            ("CD-SEM (1차)", "9월: Align Fail 자동 대응 Agent 투입 (R3 CD-SEM 전체, 현 26대)", "셋업 절차 지식 자산화", "보조: 반복 입력 대행", "자율: ARC 적용 90% 이상"),
            ("Thickness (1차)", "9월: Film 10 layer 이하 의뢰건 90% 이상 자동화", "셋업 절차 지식 자산화", "보조: 반복 입력 대행", "자율: ARC 적용 90% 이상"),
            ("Inspection (1차)", "9월: BF ARC 파이프라인 구축 및 RCP 최적화에 ARC 적용", "셋업 절차 지식 자산화", "보조: 반복 입력 대행", "자율: ARC 적용 90% 이상"),
            ("2차 (담당자 확인 필요)", "인터뷰, Workflow 조사, 작업 녹화", "7월 Weekly 미팅 합류, Workflow 구현과 자동화 테스트", "합류 후 확정", "합류 후 확정"),
            ("공정 장비 (확장 검토)", "없음", "2차 합류 결과로 확장 구조 검증 (12월 확인)", "검토 시점은 담당자 확인 필요", "")]
    t = table(s, rows, M, COL_Y, [Inches(2.4), Inches(3.1), Inches(2.9), Inches(1.95), Emu(W - 2 * M - Inches(10.35))], size=12,
          row_h=Inches(0.58), bold_col0=True, border=True, col0_color=INK)
    t.cell(5, 3).merge(t.cell(5, 4))  # 공정 장비는 2028, 2029 를 한 칸으로
    note_line(s, Inches(5.85), "2차 순서 기준", "월 의뢰 건수, 건당 셋업 시간, 1차 장비군과 접속 경로가 비슷한 정도")
    note_line(s, Inches(6.23), "2차 명단", "2026-12에 1차와 함께 지정, 목표는 합류 후 기준선 측정(2027-08)으로 확정")


def s_effect(backup=False):  # 단계별 목표와 업무 전환 효과 (01 4장). backup=True 는 rev2 의 별첨
    s = slide(("별첨: " if backup else "") + "단계별 목표와 업무 전환 효과",
              "**자동화 비율 상승**으로 엔지니어의 다른 업무 병행, 확보한 시간은 **분석 업무로 전환**")
    rows = [("시기", "푸는 문제", "산출물", "업무 전환 효과"),
            ("2027 상반기", "단순, 반복 의뢰의 Recipe를 손으로 셋업", "1차 장비군 목표 3건 (9월), 플랫폼 베타, 기준선 측정", "1차 장비군 목표 3건 9월 달성 (Thickness Film 10 layer 이하 의뢰건 90% 이상 자동화 등)"),
            ("2027 하반기", "셋업 노하우가 개인에게만 있음", "절차서, Recipe 셋업 지식 DB", "시간 절감 없음, 투입 단계 (라벨링, 검토). 단위 작업 성공 비율 (목표값 확정 예정)"),
            ("2028 보조", "반복 입력 때문에 Eng'r가 화면 앞에 묶임", "Agent가 반복 입력 대행", "자동화 비율 상승으로 엔지니어의 다른 업무 병행. 자동화 비율 목표는 2027-07 확정"),
            ("2029 자율", "반복 셋업에 Eng'r 시간이 계속 묶임", "Agent가 셋업 진행", "1차 장비군 ARC 적용 90% 이상. 시간 효과는 2027-07 확정")]
    table(s, rows, M, COL_Y, [Inches(1.6), Inches(3.3), Inches(3.3), Emu(W - 2 * M - Inches(8.2))], size=12,
          row_h=Inches(0.6), bold_col0=True, border=True, col0_color=INK)
    note_line(s, Inches(5.25), "현재 기준", "엔지니어 1명이 **하루 3~6시간**을 Recipe 대응에 사용 (경험치, Recipe Creation과 Tuning 기준)")
    note_line(s, Inches(5.63), "측정 지표", "**자동화 비율** (Agent 진행 단계 / 전체 셋업 단계)과 엔지니어 개입 시간. 처리 건수, 인원 환산은 하지 않음")
    note_line(s, Inches(6.01), "측정", "플랫폼 실행 로그로 자동 집계해 **월간 보고**. 수치는 기준선 측정(2027-02) 후 __2027-07 확정__")
    note_line(s, Inches(6.39), "전환 업무", "확보한 시간은 **Data 분석, 고도화된 장비 관리**에 사용")


def s_stage():  # rev2 본 장표: 단계별 성공 기준과 업무 전환 효과 (s_goals 의 성공 기준 + s_effect 의 업무 전환 효과, 2026-12-01 카운슬)
    # 빈칸 규칙: TF 가 운영하며 정할 값은 <X>% 대신 지표 이름과 확정 시점. 환산 수치(건수, 시간)는 별첨에만 둠
    s = slide("단계별 성공 기준과 업무 전환 효과",
              "단계마다 성공 기준을 두고 **2027-06, 09, 12에 점검**, 업무 전환 효과는 **2028 보조 단계**부터")
    rows = [("시기", "푸는 문제", "성공 기준과 점검", "업무 전환 효과"),
            ("2027 상반기", "단순, 반복 의뢰의 Recipe를 손으로 셋업",
             "CD-SEM 제안 적중률과 재측정 성공률, Thickness 자동화 비율 90% 이상, Inspection DRB 적용 디바이스 비율 (목표값 2027-01 말 확정). 2027-09 점검",
             "1차 장비군 목표 3건 달성 (9월), 플랫폼 베타 (6월), 기준선 측정"),
            ("2027 하반기", "셋업 노하우가 개인에게만 있음",
             "단위 작업 목록 가운데 Agent가 엔지니어 개입 없이 성공한 비율 (같은 작업 반복 성공 기준). 2027-12 점검",
             "시간 절감 없음, 투입 단계 (라벨링, 검토). 절차서와 Recipe 셋업 지식 DB 확보"),
            ("2028 보조", "반복 입력 때문에 Eng'r가 화면 앞에 묶임",
             "Agent 개입 범위(Agent 진행 단계 / 전체 셋업 단계), 셋업 시간 단축 (목표값 2027-07 확정)",
             "자동화 비율 상승으로 엔지니어의 다른 업무 병행. 확보한 시간은 Data 분석, 고도화된 장비 관리로 전환"),
            ("2029 자율", "반복 셋업에 Eng'r 시간이 계속 묶임",
             "ARC 적용 비율(ARC 적용 Recipe 수 / 의뢰 Recipe 수) 1차 장비군 90% 이상 (목표)",
             "Agent가 셋업 진행, 시간 효과는 2027-07 확정")]
    table(s, rows, M, COL_Y, [Inches(1.5), Inches(2.9), Inches(4.4), Emu(W - 2 * M - Inches(8.8))], size=12,
          row_h=Inches(0.68), bold_col0=True, border=True, col0_color=INK)
    note_line(s, Inches(5.6), "미달 시", "점검 시점마다 **보완, 축소, 중단** 가운데 하나를 정해 월간 보고에서 승인")
    note_line(s, Inches(5.97), "순효과", "ARC 작업 확장으로 **2028부터** 효과 파악 가능")
    note_line(s, Inches(6.34), "효과 측정", "자동화 비율을 플랫폼 실행 로그로 자동 집계해 **월간 보고** (별첨: 업무 전환 효과)")


def s_extend():  # 확장성 근거 (team, 01 4장)
    s = slide("확장성: 공정 장비로 이어질 수 있는 근거",
              "확장되는 것은 **조작 엔진과 지식화 순서**, **2차 장비군 적용 결과**(2027-12 확인)가 첫 검증")
    two_col(s, "확장되는 것", [
                "**화면만으로 조작**: 장비 API 없이 __원격 화면이 있는 장비에 적용하도록 설계__ (2차 장비군에서 검증)",
                "**장비별 코드 없이 추가**: 화면 영역 지도와 절차 정의만으로 새 장비군을 추가하도록 설계",
                "**지식화 순서 공통**: 녹화, 라벨링, Workflow 생성, 수정이 장비와 무관",
                "**안전 규칙 공통**: 엔지니어 승인, 즉시 중단, 허용 조작 범위"],
            "확장의 조건과 검증", [
                "**공정 판단은 옮겨지지 않음**: 공정 Recipe 지식은 그 장비 엔지니어가 새로 쌓아야 함",
                "**안전 기준 상향 필요**: 계측 Recipe 오류는 측정 결과에, 공정 Recipe 오류는 __Wafer에 직접 영향__",
                "**첫 검증 (2027-12)**: 2027-07에 합류한 2차 장비군이 장비별 코드 없이 공통 플랫폼에 올라가는지 확인",
                "검증 뒤 공정 장비 확장 검토. 승인, 즉시 중단, 허용 조작 기준은 __공정 장비용으로 따로 검토__"],
            h=Inches(3.9))
    fy = Inches(4.55)  # 글 아래, rev2 메모 줄(6.2)과 피드백 deck '논의' 줄 위
    x, w = col_x(0)
    fig_title(s, x, fy, w, "확장 경로: 앞 단계 검증 뒤 다음 단계")
    ag = Inches(0.4)
    nw, nh, ny = (w - 2 * ag) / 3, Inches(0.85), fy + Inches(0.28)
    steps = [("1차 장비군", "CD, THK, INS\n2027 상반기 투입", INK, WHITE, None),
             ("2차 MI 장비군", "2027-07 합류\n2027-12 첫 검증", MIST, INK, None),
             ("공정 장비", "검증 뒤\n확장 검토", WHITE, INK, LINE)]
    for i, (title, sub, fill, fc, line) in enumerate(steps):
        nx = x + i * (nw + ag)
        node(s, nx, ny, nw, nh, title, sub, fill=fill, fc=fc, line=line, **IN_COL)
        if i:
            arrow(s, nx - ag + Inches(0.06), ny + nh / 2, nx - Inches(0.06), ny + nh / 2)
    x, w = col_x(1)
    fig_title(s, x, fy, w, "그대로 확장되는 것과 장비군마다 새로 쌓는 것")
    small_table(s, [("공통 플랫폼 (그대로 확장)", "장비군별 (새로 구축)"),
                    ("화면 조작 엔진", "공정, Recipe 지식"),
                    ("지식화 순서 (녹화, 라벨링, Workflow)", "화면 영역 지도, 절차 정의"),
                    ("안전 규칙 (승인, 즉시 중단)", "안전 기준 수준 (공정 장비는 상향)")],
                x, fy + Inches(0.28), [int(w / 2)] * 2)
    if REV2:
        note_line(s, Inches(6.2), "검토 시점", "공정 장비 확장의 타당성 검토 시점은 2027-12 2차 장비군 검증 결과를 본 뒤 정하는 안 (담당자 확인 필요)")


# ---------- 피드백 검토 deck (map): 피드백 내용 → 피드백별 답변, 검토, 논의 → 추가 논의 사항 ----------
# 장표 어느 위치에 무엇을 넣었는지는 이 deck 에 적지 않는다 (2026-11-23 사용자 지시: 피드백을 마치고 최종 수정할 때 넣음).
# 위치 대응표는 feedback-response-map.md 에만 둔다.
def s_feedback():
    s = slide("피드백 내용",
              "피드백 **8건**을 질문별로 검토해 **답변**과 **더 논의할 사항**을 정리")
    rows = [("#", "피드백", "답변 요지"),
            ("1", "BP사가 하면 안 되는가, 함께 할 수 없는가", "BP사 협업은 장비군별 선택, 협업 시 개발 속도 저하 고려. RCS 녹화 영상 다운로드는 구현 완료"),
            ("2", "왜 TF인가, 다른 구성 방법은 없는가", "추진 동력, 현업 과제 인정, 두 조직을 잇는 보고 라인을 위해 TF 필요 (다른 방식 3가지와 비교)"),
            ("3", "전문 지식이 없는 구성원도 참여할 수 있는가", "개발, AI 지식 없이 평소 작업과 판단으로 참여. 초안은 AI가 쓰고 엔지니어는 확인과 수정"),
            ("4", "무엇이 문제이고 성공하면 무엇을 얻는가, 과정별 목표", "과정마다 푸는 문제, 산출물, 성공 기준을 정하고 2027-06, 09, 12에 점검"),
            ("5", "과정별 업무 전환 효과, 정량 효과", "건당 시간 단축보다 자동화 비율 상승으로 엔지니어의 다른 업무 병행 시간 확보 (현재 하루 3~6시간 대응)"),
            ("6", "연도별로 어느 장비를 하는가", "1차 장비군은 2029 ARC 적용 90% 이상, 2차 장비군은 2027 하반기 합류 후 목표 확정"),
            ("7", "공정 장비로 확장할 수 있는 근거", "확장되는 것은 조작 엔진과 지식화 순서. 2차 장비군 적용 결과(2027-12 확인)가 첫 검증"),
            ("8", "안 할 수 없는 Sales Point", "중복을 없애고 노하우를 합쳐 Recipe 업무 시간을 줄임. 지식 자산화가 선행되어야 AI Agent의 Recipe 생성 가능")]
    table(s, rows, M, COL_Y, [Inches(0.5), Inches(4.4), Emu(W - 2 * M - Inches(4.9))], size=13, row_h=Inches(0.48),
          border=True)
    note_line(s, Inches(6.5), "구성", "다음 장부터 피드백마다 **답변**(제목 아래 한 줄), **검토 내용**(본문), **논의**(맨 아래 줄) 순서")


def s_pending():  # rev2 별첨: 확정 예정 사항 (s_discuss 의 논의 사항을 임원 보고본 표현으로, 2026-12-01 카운슬)
    s = slide("별첨: 확정 예정 사항",
              "**효과 기준선**, **2차 장비군**, **R&D DMI 합의** 등 7건의 확정 방법")
    rows = [("#", "확정할 사항", "확정 방법과 시점"),
            ("1", "R&D DMI 합의: 장비군 담당 6명 참여 (절차와 상태는 담당자 확인 필요)", "승인 전 확인. TF 구성과 본인 과제 인정 방법을 확정"),
            ("2", "2차 장비군명 (담당자 확인 필요)", "순서 기준으로 후보를 정해 2026-12에 1차 장비군과 함께 지정"),
            ("3", "단계별 성공 기준의 목표값", "장비군별 점검 기준 2027-01 말, 2028~2029 목표 2027-07 확정 (기준선 측정 2027-02)"),
            ("4", "하루 Recipe 대응 시간 (현재 3~6시간)과 자동화 비율 기준선", "기준선 측정(2027-02)에서 1차 장비군 엔지니어 대상으로 확인"),
            ("5", "2027 상반기 검증 (건당 라벨링 소요 시간), 대상 엔지니어와 녹화 건은 담당자 확인 필요", "결과로 현업 엔지니어의 참여 부담을 다시 판단"),
            ("6", "RCS 업체 협업 범위 (녹화 DB 접근 경로)", "접근 경로 확인(R&D MI H/W 담당자) 결과로 협업 여부를 정함"),
            ("7", "공정 장비 확장의 타당성 검토 시점 (담당자 확인 필요)", "2027-12 2차 장비군 검증 결과를 본 뒤 검토")]
    table(s, rows, M, COL_Y, [Inches(0.5), Inches(6.2), Emu(W - 2 * M - Inches(6.7))], size=13, row_h=Inches(0.55),
          border=True, col0_color=INK)


def s_discuss():
    s = slide("추가 논의가 필요한 사항",
              "답변을 확정하려면 **효과 기준선**, **2차 장비군**, **R&D DMI 합의**의 확인이 필요")
    rows = [("#", "논의 사항", "피드백", "정해지면"),
            ("1", "하루 Recipe 대응 시간 (현재 3~6시간)과 자동화 비율 기준선", "5, 8", "기준선 측정(2027-02)에서 1차 장비군 엔지니어 대상으로 확인"),
            ("2", "2차 장비군명 (담당자 확인 필요)", "6, 7", "연도별 대상 장비의 2차 장비군 행과 합류 후 목표를 채움"),
            ("3", "장비군 담당 6명 참여의 R&D DMI 합의 (담당자 확인 필요)", "2", "TF 구성과 본인 과제 인정 방법을 확정"),
            ("4", "2027 상반기 검증 (건당 라벨링 소요 시간), 대상은 담당자 확인 필요", "3", "현업 엔지니어의 참여 부담을 측정값으로 답함"),
            ("5", "과정별 성공 기준의 목표값", "4", "장비군별 점검 기준 2027-01 말, 2028~2029 목표 2027-07에 확정"),
            ("6", "RCS 업체 협업 범위 (녹화 DB 접근 경로)", "1", "접근 경로 확인 결과로 협업 여부를 정함"),
            ("7", "공정 장비 확장의 타당성 검토 시점 (담당자 확인 필요)", "7", "2027-12 2차 장비군 검증 결과를 본 뒤 검토")]
    table(s, rows, M, COL_Y, [Inches(0.5), Inches(5.6), Inches(0.9), Emu(W - 2 * M - Inches(7.0))], size=13, row_h=Inches(0.55),
          border=True, col0_color=INK)


def s_tf_limits():  # 피드백 2: 각자 추진의 한계와 TF가 필요한 이유 (01 5장)
    # 2026-12-01 사용자 수정: 개발 반복과 노하우 미공유를 하나로 합침, 담당자 의존 항목 삭제, 항목 이름은 짧은 명사형
    s = slide(("별첨: " if REV2 else "") + "장비군별 각자 추진의 한계와 TF가 필요한 이유",
              "각자 추진은 **같은 개발을 장비군 수만큼 반복**, TF로 **동력, 현업 과제 인정, 보고 라인** 확보")
    two_col(s, "장비군별 각자 추진의 한계", [
                "**개발 중복과 반복**: 화면 조작 엔진, 모델 서빙과 운영, Workflow 작성, 안전 장치를 장비군마다 별도 개발. 한 장비군이 해결한 문제(자동화 방법, 사내 DB 테이블)를 다른 장비군이 재해결",
                "**개발 착수의 한계**: 개발 가능한 담당자가 있는 장비군만 진행",
                "**AI Governance**: 장비마다 다른 안전 기준 (승인, 즉시 중단, 조작 허용 등)",
                "**제한된 개발 자원**: 팀별로 할당된 개발 자원의 한계와 운용의 어려움"],
            "TF가 필요한 이유", [
                "**프로젝트 리드 동력**: 한 책임자가 공통 플랫폼과 장비군별 목표 총괄",
                "**현업 과제 인정**: TF 참여의 __본인 과제 인정__으로 참여 동력 확보",
                "**두 조직을 잇는 보고 라인**: 기반기술센터 AI/DT TF와 R&D DMI의 같은 목표, 같은 보고 체계",
                "**협조 요청 방식의 한계**: AX 파트 과제 + 현업 협조 요청은 __본인 과제 미포함__으로 참여 동력 부재"])


def s_quant():  # 피드백 5: 업무 전환 효과 (01 4장)
    # 2026-12-01 사용자 수정으로 다시 구성: 처리 건수 환산과 "8시간, 2~3건, 2~3명분" 계산을 뺌.
    # 이유: Agent가 진행해도 작업 시간이 크게 줄지 않아 전 과정 자동화 전에는 정량화가 어려움. 효과는 자동화 비율 상승에 따른 다른 업무 병행
    s = slide("별첨: 업무 전환 효과" if REV2 else "업무 전환 효과",
              "건당 시간 단축보다 **자동화 비율 상승**으로 엔지니어의 **다른 업무 병행 시간** 확보")
    two_col(s, "현재", [
                "**하루 3~6시간**을 Recipe 대응에 사용 (엔지니어 1명 기준)",
                "대응 중에는 반복 입력 때문에 화면 앞에 묶여 __다른 업무 병행 어려움__",
                "Data 분석, 고도화된 장비 관리에 쓸 시간 부족"],
            "ARC 적용 후", [
                "**건당 작업 시간은 비슷**: Agent가 진행해도 작업 속도의 큰 차이 없음",
                "**자동화 비율의 단계적 상승**: Agent 진행 구간 확대, 엔지니어 개입 구간 축소",
                "**다른 업무 병행**: Agent 진행 중 엔지니어는 확인과 승인, 나머지 시간은 __Data 분석과 장비 관리 고도화__에 사용"],
            h=Inches(2.75))
    y = Inches(5.1)
    for label, body in [
            ("정량화 한계", "전 과정 자동화 전에는 시간 절감의 정량화 어려움. 처리 건수, 인원 환산은 하지 않음"),
            ("측정 지표", "**자동화 비율** (Agent 진행 단계 / 전체 셋업 단계)과 엔지니어 개입 시간"),
            ("측정 방법", "플랫폼 실행 로그로 자동 집계해 월간 보고. 기준선 측정 2027-02, 목표값 __2027-07 확정__"),
            ("순효과", "2027은 투입 단계(라벨링, 검토)라 순효과는 2028 보조 단계부터")]:
        note_line(s, y, label, body)
        y += Inches(0.4)


def s_goals():  # 피드백 4: 과정별 목표와 성공 기준 (01 4장 효과 지표와 측정 기준, 7장 장비군별 판정 지표)
    s = slide("과정별 목표와 성공 기준",
              "과정마다 **푸는 문제, 산출물, 성공 기준**을 정하고 **2027-06, 09, 12에 점검**")
    rows = [("시기", "푸는 문제", "산출물", "성공 기준", "점검"),
            ("2027 상반기", "단순, 반복 의뢰의 Recipe를 손으로 셋업", "1차 장비군 목표 3건 (9월), 플랫폼 베타 (6월), 기준선 측정",
             "CD-SEM: Agent 제안 적중률과 재측정 성공률. Thickness: 자동화 비율 90% 이상. Inspection: DRB 적용 디바이스 비율 (목표값 2027-01 말 확정)", "2027-06, 09"),
            ("2027 하반기", "셋업 노하우가 개인에게만 있음", "절차서, Recipe 셋업 지식 DB, 2차 장비군 합류",
             "단위 작업 목록 가운데 Agent가 엔지니어 개입 없이 성공한 비율 (같은 작업 반복 성공 기준, 목표값 확정 예정)", "2027-12"),
            ("2028 보조", "반복 입력 때문에 Eng'r가 화면 앞에 묶임", "Agent가 반복 입력 대행",
             "Agent 개입 범위(Agent 진행 단계 / 전체 셋업 단계), 셋업 시간 단축 (목표값 2027-07 확정)", "2028"),
            ("2029 자율", "반복 셋업에 Eng'r 시간이 계속 묶임", "Agent가 셋업 진행",
             "ARC 적용 비율(ARC 적용 Recipe 수 / 의뢰 Recipe 수) 1차 장비군 90% 이상", "2029")]
    table(s, rows, M, COL_Y, [Inches(1.4), Inches(2.7), Inches(2.7), Inches(4.4), Emu(W - 2 * M - Inches(11.2))], size=12,
          row_h=Inches(0.68), bold_col0=True, border=True, col0_color=INK)
    note_line(s, Inches(5.75), "미달 시", "목표 달성 확인 시점마다 **보완, 축소, 중단** 가운데 하나를 정해 월간 보고에서 승인")


def discuss_line(s, body):
    """피드백 답변 장 맨 아래의 '논의' 줄. 자리가 모자라면 본문을 세로로 줄여서 넣는다."""
    shapes = [sh for sh in s.shapes if sh.top > Inches(1.1)]
    bottom = max(sh.top + sh.height for sh in shapes)
    f = min(1, (SRC_BOTTOM - Inches(0.5) - COL_Y) / (bottom - COL_Y))
    if f < 1:
        for sh in shapes:
            sh.top, sh.height = round(COL_Y + (sh.top - COL_Y) * f), round(sh.height * f)
            if sh.has_table:
                for r in sh.table.rows:
                    r.height = round(r.height * f)
    y = SRC_BOTTOM - Inches(0.4)
    rule(s, M, y, W - 2 * M)
    text(s, M + Inches(0.08), y, W - 2 * M - Inches(0.16), Inches(0.4),
         [[("【논의】 ", {"bold": True})] + runs_of(body)],
         size=LV3, anchor=MSO_ANCHOR.MIDDLE)


def answer(n, q, make, discuss=None):
    """기존 슬라이드를 피드백 답변 장으로 다시 쓴다: 제목은 '피드백 N. 질문', 핵심 메시지는 '답변', 본문은 검토 내용, 맨 아래는 '논의'."""
    def run():
        global TITLE
        TITLE = f"피드백 {n}. {q}"
        make()
        if discuss:
            discuss_line(prs.slides[len(prs.slides) - 1], discuss)
    return run


# 피드백 검토 deck: 표지, 피드백 내용, 피드백별 답변과 검토와 논의, 추가 논의 사항
MAP = [lambda: s_cover("ARC TF 기획안 피드백 검토", "피드백 8건의 검토 내용과 답변, 논의 사항"), s_feedback,
       answer(1, "BP사가 하면 안 되는가, 함께 할 수 없는가", s_bp,
              "RCS 업체와의 협업 범위는 **녹화 DB 접근 경로 확인**(R&D MI H/W 담당자) 결과로 정함"),
       answer(2, "왜 TF인가, 다른 구성 방법은 없는가", s_why_tf),
       answer(2, "각자 추진의 한계와 TF가 필요한 이유", s_tf_limits,
              "장비군 담당 6명의 TF 참여를 **본인 과제로 인정**하는 방법, R&D DMI와 합의하는 절차 (담당자 확인 필요)"),
       answer(3, "전문 지식이 없는 구성원도 참여할 수 있는가", s_engineer_role,
              "2027 상반기 검증의 **대상 엔지니어와 녹화 건** (담당자 확인 필요). 결과(건당 라벨링 소요 시간)로 참여 부담을 다시 판단"),
       answer(4, "무엇이 문제이고, 과정별 목표는 무엇인가", s_goals,
              "성공 기준의 **목표값**은 장비군별 점검 기준 2027-01 말, 2028~2029 목표 2027-07에 확정 (기준선 측정 2027-02)"),
       answer(5, "정량적 업무 전환 효과는 무엇인가", s_quant,
              "**하루 Recipe 대응 시간**(현재 3~6시간)과 자동화 비율 기준선을 기준선 측정(2027-02)에서 확인"),
       answer(6, "연도별로 어느 장비를 하는가", s_equip,
              "**2차 장비군명** 미정 (담당자 확인 필요). 순서 기준으로 후보를 정해 2026-12에 1차 장비군과 함께 지정"),
       answer(7, "공정 장비로 확장할 수 있는 근거는 무엇인가", s_extend,
              "공정 장비 확장의 **타당성 검토 시점** (담당자 확인 필요). 2027-12 2차 장비군 검증 결과를 본 뒤 정하는 안"),
       answer(8, "안 할 수 없는 Sales Point는 무엇인가", s_why,
              "정량 근거는 \"하루 3~6시간 대응\" 하나임. **기준선 측정(2027-02) 전에 쓸 근거**를 더 확보할지 논의"),
       s_discuss]
# rev2 (2026-12-01 카운슬, 2026-12-02 참여 방법 장 삭제): 본 장표 14장 + E.O.D + 별첨 3장. 피드백 8건의 답변을 모두 본 장표의 제목과 요약문에서 답한다.
# 순서는 필요성, 방식 비교를 조직도 앞에 둠. 장표에는 "피드백 N", "팀장" 표현을 쓰지 않는다 (대응표는 feedback-response-map.md)
# 2026-11-23 카운슬의 본 10장 + 별첨 2장 안은 대면 보고가 전제였고 확인되지 않아 뒤집음
BOSS = [s_cover, s_why, s_status, s_why_tf, s_bp, s_team, lambda: s_platform(merged=True),  # 참여 방법 장은 뺌: 7장에서 역할을 설명 (2026-12-02)
        s_exec_roadmap, s_stage, s_kanban, s_equip, s_extend, s_safety, s_decision,
        s_eod, s_tf_limits, s_quant, s_pending]  # 업무 전략 1, 2(s_assets, s_where)는 team deck에만 둠
TEAM = [s_cover, s_why, s_status, s_team, s_why_tf, s_bp, s_engineer_role, s_assets, s_where,
        lambda: s_platform(merged=True), s_offline, s_online, s_gates, s_eval, s_stack,
        s_exec_roadmap, s_equip, s_effect, s_extend, s_kanban, s_safety, s_decision, s_eod, s_why_not_llm]
EXEC = [lambda: s_cover("Auto Recipe Creation TF", None), s_status, lambda: s_platform(merged=True),
        s_team, s_exec_roadmap]
# arc-tf-proposal.pptx 는 팀장 피드백 전 보고본(8장)으로 보존하고 다시 만들지 않는다. boss 는 rev2 로 저장한다 (2026-11-23)
DECKS = {"boss": ("arc-tf-proposal-rev2.pptx", BOSS), "team": ("arc-tf-team-full.pptx", TEAM),
         "exec": ("arc-tf-exec-summary.pptx", EXEC), "map": ("arc-tf-feedback-map.pptx", MAP)}


def _lang_parts(text):
    """글을 한글 구간과 영문 구간으로 나눈다. 숫자, 공백, 기호는 앞 구간에 붙인다."""
    parts = []  # [lang, text]
    for ch in text:
        if "\u3131" <= ch <= "\u318e" or "\uac00" <= ch <= "\ud7a3":
            k = "ko-KR"
        elif ch.isascii() and ch.isalpha():
            k = "en-US"
        else:
            k = None
        if not parts:
            parts.append([k, ch])
        elif k is None or parts[-1][0] in (None, k):
            parts[-1][0] = parts[-1][0] or k
            parts[-1][1] += ch
        else:
            parts.append([k, ch])
    return [(k or "ko-KR", t) for k, t in parts]


def set_proof_lang(el):
    """교정 언어 지정. PowerPoint 가 직접 친 글에 하듯 run 을 한글, 영문 구간으로 쪼개
    한글은 ko-KR, 영문은 en-US 로 둔다. 없으면 박스를 건드릴 때 한글에, 전부 ko-KR 이면
    영문에 맞춤법 빨간 줄이 생긴다 (2026-12-09 사용자)."""
    for r in list(el.iter(qn("a:r"))):
        t = r.find(qn("a:t"))
        last = r
        for i, (lang, txt) in enumerate(_lang_parts(t.text or "")):
            cur = r if i == 0 else copy.deepcopy(r)
            if i:
                last.addnext(cur)
            cur.find(qn("a:t")).text = txt
            rPr = cur.get_or_add_rPr()
            rPr.set("lang", lang)
            rPr.set("altLang", "en-US" if lang == "ko-KR" else "ko-KR")
            last = cur


def build(target):
    global REV2
    out_name, slides = DECKS[target]
    REV2 = target == "boss"
    new_deck()
    for make in slides:
        make()
    # Windows PowerPoint flags non-integer EMU (e.g. x="4673498.33") as needing repair.
    # Divisions like W / 2 yield floats, so round every coordinate once here.
    for sl in prs.slides:
        for el in sl._element.iter():
            for k in ("x", "y", "cx", "cy", "w", "h"):
                v = el.get(k)
                if v and "." in v:
                    el.set(k, str(round(float(v))))
        # 한글 단어 잘림 방지: 한국어 PowerPoint 는 '한글 단어 잘림 허용'(latinLnBrk=1)이 기본이라, 회사 마스터에
        # 붙여 넣으면 마스터 값을 물려받아 단어 중간에서 줄이 바뀐다. 문단마다 0 을 직접 적어 둔다 (2026-12-08)
        for p in sl._element.iter(qn("a:p")):
            p.get_or_add_pPr().set("latinLnBrk", "0")
        # 교정 언어 지정: 없으면 박스를 건드릴 때 한글에 맞춤법 빨간 줄이 생긴다 (2026-12-09 사용자)
        set_proof_lang(sl._element)
        cover = sl is prs.slides[0] or sl.shapes[0].name == "E.O.D"
        left = re.findall(r"<[^>]+>", "".join(t.text or "" for t in sl._element.iter(qn("a:t"))))
        assert not left, f"{out_name}: 빈칸은 '{ASK}' 문구로 쓴다 {left}"
        for sh in sl.shapes:
            if sh.top <= Inches(1.1):  # 제목과 핵심 메시지는 그대로
                continue
            if cover:  # 표지와 E.O.D 는 적은 좌표 그대로
                continue
            # 본문: SRC_TOP~SRC_BOTTOM 을 BODY_TOP~BODY_BOTTOM 으로 옮기며 같은 비율로 늘린다
            sh.top = round(BODY_TOP + (sh.top - SRC_TOP) * STRETCH)
            sh.height = round(sh.height * STRETCH)
            if sh.has_table:  # 표 높이는 행 높이가 정한다
                for r in sh.table.rows:
                    r.height = round(r.height * STRETCH)
    prs.save(HERE / out_name)
    print(f"wrote {out_name}, {len(prs.slides)} slides")


if __name__ == "__main__":
    for target in sys.argv[1:] or DECKS:
        build(target)
