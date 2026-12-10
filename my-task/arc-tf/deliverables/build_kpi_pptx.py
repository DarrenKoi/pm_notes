"""2027 ARC 중점 추진 과제와 KPI deck (arc-tf-kpi.pptx).

원본은 my-task/arc-tf/09-kpi-2027.md. 장표 내용은 여기 직접 적혀 있어 .md 를 고치면 손으로 맞춘다.
배치, 색, 글꼴 helper 는 build_pptx.py 것을 그대로 쓴다.
    python my-task/arc-tf/deliverables/build_kpi_pptx.py
"""
import re

import build_pptx as B
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION

from build_pptx import BLUE, INK, LINE, M, SILVER, SUB, WHITE, W, Inches, col_x, fig_title, mini, runs_of, slide, table, text, box

COL_Y = B.COL_Y
COL_H = B.SRC_BOTTOM - B.COL_Y  # build 가 BODY_TOP~BODY_BOTTOM 으로 늘린다


def panel(s, x, y, w, h, head, sections):
    """[머리] + 구분선 아래 소제목(○)별 글머리(-) 목록. sections: [(소제목, [항목])]. 항목이 '!' 로 시작하면 줄 전체 강조(최종 목표)."""
    B.section(s, x, y, w, head)
    text(s, x + Inches(0.08), y + B.HEAD_H + Inches(0.15), w - Inches(0.16), h - B.HEAD_H - Inches(0.15),
         sec_paras(sections), size=B.LV3, gap=0.35, spacing=1.05)


def split_tbd(runs):
    """<확인> 자리만 빨강으로: text() 는 '<' 가 든 조각 전체를 빨강으로 칠하므로 조각을 나눈다."""
    return [(p, o) for t, o in runs for p in re.split(r"(<[^>]+>)", t) if p]


def two_panels(s, left, right, h=COL_H):
    gap = Inches(0.4)
    cw = (W - 2 * M - gap) / 2
    panel(s, M, COL_Y, cw, h, "문제점과 과제 목표", left)
    panel(s, M + cw + gap, COL_Y, cw, h, "추진 전략 / 기대효과", right)


def flow(s, y, label, steps, h=Inches(0.62)):
    """가로 흐름 그림: 왼쪽 머리말 + 단계 상자와 화살표. steps: [(제목, 설명, 채움색, 글자색)]"""
    lw = Inches(1.5)
    text(s, M, y, lw, h, [[(label, {"bold": True, "color": BLUE})]], size=13, anchor=B.MSO_ANCHOR.MIDDLE)
    gap = Inches(0.42)
    x0 = M + lw
    nw = (W - M - x0 - gap * (len(steps) - 1)) / len(steps)
    for i, (title, sub, fill, fc) in enumerate(steps):
        x = x0 + i * (nw + gap)
        B.node(s, x, y, nw, h, title, sub, fill=fill, fc=fc, size=13)
        if i:
            B.arrow(s, x - gap + Inches(0.06), y + h / 2, x - Inches(0.06), y + h / 2, color=SUB)


def s_cover():
    B.s_cover("2027 ARC 중점 추진 과제와 KPI", "Auto Recipe Creation TF")


def s_status():
    # 제안서의 2026 ARC 추진 현황 장을 그대로 쓰고, 세 컬럼 아래 Computer-use 설명을 더함 (2026-12-08 사용자)
    B.s_status(cu=True)


def s_review():
    s = slide("2026 과제 점검",
              "2026 목표는 장비군별 개별 진행에 머묾, 2027은 **장비군별 KPI**로 재설정")
    rows = [("2026 과제", "2026 목표", "진행 결과", "2027 반영"),
            ("1. 기반기술 Solution Agentic AI 환경 구축", "협업 조직 의뢰, Solution 제공, 결과 회신 자동화",
             "Thickness 의뢰부터 Recipe 생성까지 ARC Pipeline, Inspection 의뢰서 DB화. 장비군 공통 환경은 미구축", "과제 2 (공통 플랫폼 기반)"),
            ("2. AI Agent MI 장비 ARC 개발", "CD-SEM 계측 Solution 1개 제품 Setup 자동화 30%",
             "Align Fail 자동 대응 Agent Offline 테스트 중. 현재 Setup 자동화 수준 측정 전", "과제 1 장비군별 목표로 재설정"),
            ("3. MI Recipe 생성 업무 환경 개선", "단계별 자동화, Data 이상 유무 판정 지능화",
             "장비군별 개별 자동화 (CD Align Fail, Thickness Pipeline, Inspection DRB Tuning). Data 이상 판정 <확인: 진행 여부>", "과제 1, 2"),
            ("4. MI ARC 진척 점검과 진척률 관리", "주요 BP사 TRA*로 자동화 적용, 진척률 관리",
             "BP사 합류는 장비군별 선택으로 정리 (합류 시 개발 속도 저하). RCS 녹화 영상 다운로드 구현", "과제 아님. 현재 자동화 수준 측정과 진척률은 KPI 보조 지표로 관리")]
    table(s, rows, M, COL_Y, [Inches(2.9), Inches(2.9), Inches(4.2), W - 2 * M - Inches(10.0)],
          size=14, row_h=Inches(0.85), bold_col0=True, border=True, col0_color=INK)
    text(s, M, COL_Y + Inches(0.85 * 5 + 0.04), W - 2 * M, Inches(0.2),  # 용어 부연은 표 아래 오른쪽 작은 글자 (style-guide)
         "* TRA (Tech Roadmap Alignment): 자사와 BP사 간 기술 로드맵 조율", size=B.NOTE, color=SUB, align=B.PP_ALIGN.RIGHT)


# 2027 중점 추진 과제 표: 실제 제출 장표 양식 (2026-12-08 사용자). 열 3개, 글자 9pt.
# 큰 과제는 "ARC Agentic AI 개발과 공통 ARC 플랫폼 구축" 하나, 두 갈래(현장 투입, 지식 자산화)는 선정 배경 및 추진 방향 칸 안에 축약 (2026-12-08)
PLAN = [
    ("ARC Agentic AI 개발과 공통 ARC 플랫폼 구축", "계측/분석 장비 Setup 자동화 Agent (CD-SEM, Thickness, Inspection)",
     [("선정 배경", [
         "신규 Device, Scheme, 공정 변경 시 의뢰부터 Recipe 수정까지 Manual Setup",
         "장비군별 ARC 개별 진행 (ARC 작업 노하우 분산), Offline 테스트 단계에 머물러 생산라인 투입으로 나아가기 위한 조치 필요",
         "장기적인 Recipe 작성 이력과 노하우 관리 필요: 개인 경험으로만 남아 인력 이동(TF 파견, 순환) 때마다 다시 파악, 지식 DB는 Inspection(RAG)뿐"]),
      ("추진 방향", [
         "① 장비군별 ARC 단계적 현장 투입: 단위 작업 자동화 → 제한적 투입 (Eng'r 모니터링) → 검증 범위 확대",
         "② 공통 ARC 플랫폼 기반 지식 자산화: 작업 녹화 → 절차, 노하우 추출 → Workflow DB, 하이브리드 실행 엔진(생성형 AI + Rule, CV, ML/DL)",
         "단위 작업은 2027 간단한 작업부터, 2028 복잡한 작업으로 고도화"])],
     [("정량", [
         "CD-SEM: Align Fail 자동 대응 Agent 투입, R3 CD-SEM 전체 (현 26대, 9월)",
         "Thickness: Recipe 자동 생성 90% 이상, Film 10 layer 이하 (9월)",
         "Inspection (BF): ARC 파이프라인 구축 및 RCP 최적화에 ARC 적용 (9월)",
         "Workflow DB 10건 이상, 간단한 단위 작업 무수정 완료 90% 이상 (유형별 20회 이상)",
         "공통 ARC 플랫폼 베타, 2차 장비군 <확인: N>개 합류"]),
      ("정성", ["노하우의 지식 자산화, 생산라인 투입 검증 절차 확립"])]),
]


def cell_paras(c, paras, size=9):
    """표 칸에 여러 문단 쓰기. paras: [[(글, 옵션)]]. <확인> 자리는 빨강"""
    tf = c.text_frame
    tf.word_wrap = True
    c.vertical_anchor = B.MSO_ANCHOR.TOP
    c.margin_top = c.margin_bottom = Inches(0.06)
    for k, runs in enumerate(paras):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        if k == 0:
            p.text = ""
        for t, o in split_tbd(runs):
            r = p.add_run(); r.text = t
            r.font.name, r.font.size = B.FONT, B.Pt(size)
            r.font.bold = o.get("bold", False)
            r.font.color.rgb = B.TBD if "<" in t else o.get("color", INK)


def sections(secs):
    out = []
    for head, items in secs:
        out.append([(head, {"bold": True, "color": BLUE})])
        out += [[("- " + t, {})] for t in items]
    return out


def s_plan():
    s = slide("2027 중점 추진 과제",
              "2026 4개 과제를 **ARC Agentic AI 개발과 공통 ARC 플랫폼 구축**으로 재편")
    rows = [("과제명", "선정 배경 및 추진 방향", "2027 목표")] + [("", "", "")] * len(PLAN)
    widths = [Inches(2.0), Inches(5.6), W - 2 * M - Inches(7.6)]
    hs = [Inches(0.35)] + [Inches(1.75)] * len(PLAN)
    t = table(s, rows, M, COL_Y, widths, size=11, row_h=hs[1])
    for r, hh in zip(t.rows, hs):
        r.height = hh
    for i, (name, sub, why, goal) in enumerate(PLAN, start=1):
        cell_paras(t.cell(i, 0), [[(name, {"bold": True})]] + ([[(sub, {"color": SUB})]] if sub else []), size=10)
        t.cell(i, 0).vertical_anchor = B.MSO_ANCHOR.MIDDLE
        cell_paras(t.cell(i, 1), sections(why))
        cell_paras(t.cell(i, 2), sections(goal))
    o = box(s, M, COL_Y, sum(widths, Inches(0)), sum(hs, Inches(0)), fill=WHITE, line=INK)  # 표 바깥선
    o.fill.background(); o.line.width = B.Pt(1.25)


def s_summary():
    # KPI 요약표: 중점 추진 과제보다 상위 관리용 (2026-12-08 사용자 양식). 목표와 근거는 우리 2027 계획 기준 (2026 KPI 형식, 80점 따르지 않음)
    s = slide("2027 KPI 요약",
              "2026 Offline 테스트 단계에서 **3개 장비군 9월 인라인 적용**으로 한 단계 진전")
    rows = [("구분", "KPI", "비중", "2027 목표", "목표 설정 근거"), ("", "", "", "", "")]
    widths = [Inches(1.3), Inches(2.5), Inches(0.9), Inches(3.6), W - 2 * M - Inches(8.3)]
    t = table(s, rows, M, COL_Y, widths, size=12, row_h=Inches(2.6))
    t.rows[0].height = Inches(0.4)
    cells = [
        [[("<확인: 구분>", {"bold": True})]],
        [[("계측/분석 장비 Setup 자동화 Agent", {"bold": True})], [("ARC Agentic AI (AI/DT)", {})]],
        [[("15%", {"bold": True, "color": BLUE})]],
        [[("3개 장비군 ARC 인라인 적용 @9월", {"bold": True})],  # 2026-12-08: @6월 → @9월, 장비군은 CD, THK, INS 로 줄여 씀
         [("- CD: Align Fail 자동 대응 Agent 투입 (R3 CD-SEM 전체, 현 26대)", {})],
         [("- THK: 의뢰 Recipe 자동 생성 비율 90% 이상 (Film 10 layer 이하)", {})],
         [("- INS: RCP 최적화 작업에 ARC 적용", {})],
         [("- 투입 방식: Eng'r 모니터링하에 투입, RCP 작업 성공 여부 판정은 Eng'r → 지식 자산화", {})],
         [("- 보조 지표: ARC 과제 진척률 35% @12월 (단계 목표 달성 기준*)", {})]],
        [[("ARC를 실제 Inline에 적용하기 위한 조치 필요", {"bold": True})],  # 2026-12-08: '2026 Offline 테스트 단계' 머리와 설명을 이 한 줄로
         [("단계적 현장 투입", {"bold": True, "color": BLUE})],
         [("- ARC 검증된 Recipe만 Inline에 투입 → 검증 범위 확대", {})],
         [("공통 플랫폼 지식 자산화", {"bold": True, "color": BLUE})],
         [("- 하반기 Workflow DB 10건 이상, 단위 작업 무수정 완료 90% 이상으로 2028 보조, 2029 자율 단계 기반 (진척률 2029 100%)", {})]],
    ]
    for j, paras in enumerate(cells):
        cell_paras(t.cell(1, j), paras, size=12)
        t.cell(1, j).vertical_anchor = B.MSO_ANCHOR.MIDDLE
    o = box(s, M, COL_Y, sum(widths, Inches(0)), Inches(3.0), fill=WHITE, line=INK)  # 표 바깥선
    o.fill.background(); o.line.width = B.Pt(1.25)
    text(s, M, COL_Y + Inches(3.05), W - 2 * M, Inches(0.2),
         "* 진척률: 과제별 단계 목표 달성분의 누적 비중을 두 과제 평균 (2027-12 = 과제 1 30%, 과제 2 40%)",
         size=B.NOTE, color=SUB, align=B.PP_ALIGN.RIGHT)
    text(s, M, COL_Y + Inches(3.35), W - 2 * M, Inches(0.5), [
        [("참고 2026  ", {"bold": True, "color": SUB})] + [("목표 \"Metrology & Inspection 장비 ARC 적용 15% 이상 @12월 (80점)\", "
                                                        "근거 \"주요 MI 장비 27종 대상 중 ARC를 통해 THK, DarkField 장비 우선 적용\"", {"color": SUB})]], size=11)


def sec_paras(sections):
    """소제목(앞에 ○, 2026-12-09 사용자)별 글머리(-, 2026-12-10 사용자) 목록 문단. 항목이 '!' 로 시작하면 줄 전체 강조, '=' 로 시작하면 글머리 없는 요약 문구(굵게)"""
    paras = []
    for sub, items in sections:
        paras.append([("○ " + sub, {"bold": True, "color": BLUE, "size": B.LV2})])
        for t in items:
            if t.startswith("="):
                paras.append([(t[1:], {"bold": True})])
            elif t.startswith("!"):
                paras.append([("- " + t[1:].replace("**", ""), {"bold": True, "underline": True})])
            else:
                paras.append([("- ", {"bold": True})] + split_tbd(runs_of(t)))
    return paras


def frame(s, x, w, head):
    """[머리] + 구분선 (본문은 호출한 쪽이 y 를 정해 채움)"""
    B.section(s, x, COL_Y, w, head)


# 제안서 '핵심 개발 방향'(build_pptx.s_platform)의 RAG Workflow 순환을 반 컬럼 폭으로 줄인 것 (2026-12-08 사용자).
# 제목은 제안서 그대로, 설명은 좁은 박스용 짧은 문구. 글 폭은 맑은 고딕 기준으로 박스 안쪽 폭의 95% 안에 들게 맞춤.
# ③ 제목만 한 줄에 안 들어가 의미 단위로 끊고, 머리줄 높이는 네 박스 모두 두 줄 기준으로 같게 둠
CYCLE = [("① 녹화 추출, 라벨링", "녹화에서 작업 추출", "Eng'r가 라벨링"),
         ("② RAG 저장", "Recipe 셋업 지식 DB", "절차, 노하우 저장"),
         ("③ Workflow\n생성, 실행", "RAG로 초안 생성", "승인 버전만 실행"),
         ("④ 준수 확인, 수정", "Workflow 준수 확인", "틀리면 Eng'r 수정")]


def platform_cycle(s, x0, y0, w):
    """머리말 + ①~④ 상자(흰 바탕, 밝은 회색 머리줄, 회색 꺾쇠) + ④→② 주황 되먹임선 + 순환 설명 (모두 9pt)"""
    text(s, x0, y0, w, Inches(0.2), [[("공통 플랫폼 흐름: RAG Workflow 순환", {"bold": True, "color": BLUE})]], size=9)
    ag = Inches(0.12)
    bw = (w - ag * 3) / 4
    by, bh, hh = y0 + Inches(0.26), Inches(0.84), Inches(0.34)
    for i, (head, *body) in enumerate(CYCLE):
        x = x0 + i * (bw + ag)
        box(s, x, by, bw, bh, fill=WHITE, line=LINE)
        box(s, x, by, bw, hh, fill=SILVER)
        text(s, x + Inches(0.04), by, bw - Inches(0.08), hh, head.split("\n"), size=9, bold=True,
             align=B.PP_ALIGN.CENTER, anchor=B.MSO_ANCHOR.MIDDLE, spacing=1.0, gap=0)
        text(s, x + Inches(0.04), by + hh, bw - Inches(0.08), bh - hh, list(body), size=9,
             align=B.PP_ALIGN.CENTER, anchor=B.MSO_ANCHOR.MIDDLE, spacing=1.0, gap=0.25)
        if i:
            # 간격이 좁아 연한 회색 꺾쇠는 안 보임: 진회색 (연결선은 얇고 진한 회색, style-guide)
            a = s.shapes.add_shape(B.MSO_SHAPE.CHEVRON, x - ag / 2 - Inches(0.035), by + bh / 2 - Inches(0.09),
                                   Inches(0.07), Inches(0.18))
            a.fill.solid(); a.fill.fore_color.rgb = B.DARK; a.line.fill.background(); a.shadow.inherit = False
    # 되먹임: ④ 아래 → ② 아래 (제안서 그림과 같은 주황 선)
    c2, c4 = x0 + bw * 1.5 + ag, x0 + bw * 3.5 + ag * 3
    fb, ry = by + bh, by + bh + Inches(0.12)
    B.arrow(s, c4, fb, c4, ry, color=B.ORANGE, head=False)
    B.arrow(s, c4, ry, c2, ry, color=B.ORANGE, head=False)
    B.arrow(s, c2, ry, c2, fb + Inches(0.02), color=B.ORANGE)
    text(s, x0, y0 + Inches(1.3), w, Inches(0.2),  # 왼쪽 그림 설명 줄과 같은 높이
         [[("순환: ④의 엔지니어 수정 내용은 검토, 승인 후 새 버전으로 ②에 저장, 다음 Workflow에 반영", {"color": B.ORANGE, "bold": True})]], size=9)


FIG_Y = Inches(1.86)  # 좌우 그림 머리말 높이 (문제점 글이 길어져 2.0 에서 올림, 아래에 진척률 표 자리)
# 과제별 진척률 타겟: PROGRESS 의 누적 비중과 같은 값 (2026-12-09 사용자)
TARGET = [("과제별 진척률 타겟", "2027-06", "2027-12", "2028", "2029"),
          ("1차 장비군 ARC 투입", "15%", "30%", "60%", "100%"),
          ("공통 플랫폼 구축", "20%", "40%", "70%", "100%")]


def s_direction():
    # 제출 장표 양식 (2026-12-08): 본문 11pt, 그림은 컬럼 안에 9pt
    s = slide("2027 ARC 추진 방향",
              "장비군별 ARC 고도화와 **공통 플랫폼을 통한 Recipe Setup 지식 자산화** 병행 (ARC 적용 진척률 65% @'28)")
    for r in s.shapes[-1].text_frame.paragraphs[0].runs:  # 요약 문구가 길어 20pt 로는 두 줄: 이 장만 17pt
        r.font.size = B.Pt(17)
    gap = Inches(0.4)
    cw = (W - 2 * M - gap) / 2
    pad, size = Inches(0.25), 11
    lx, rx = M, M + cw + gap
    iw = cw - 2 * pad

    # 왼쪽: 문제점 + 그림(장비군별 개별 구현) + 2027 과제 목표
    frame(s, lx, cw, "문제점과 과제 목표")
    # 메인 문구(○) 아래에 문제점 3개 (2026-12-09 사용자. ARC 배포 기술 항목은 뺌)
    text(s, lx + pad, COL_Y + Inches(0.6), iw, Inches(1.2), sec_paras([("AI 기반 MI 업무 개선 필요", [
        "**장비군별 개별 추진 불합리**: CD, THK, INS 각자 ARC 진행. 화면 조작, 모델 테스트 및 운영, Workflow __중복 작성__. 노하우 공유 없음",
        "**Recipe 이력 관리**: MI 엔지니어 TF 순환 파견 정책으로 Recipe Setup 품질 유지 및 작성 __이력 파악 어려움__",
        "**Offline 테스트 단계에 정체**: 장비군별 ARC 기능은 구현하고 __Inline 투입__으로 진행하기 위한 조치 필요"])]),
        size=size, gap=0.15, spacing=1.0)
    fy = COL_Y + FIG_Y
    # 2026 장비군별 개별 구현: 같은 단계를 장비군마다 다른 기술로 풀었고 지식 DB는 Inspection뿐 (2026-12-08, 같은 칸 3개 반복 대신)
    text(s, lx + pad, fy, iw, Inches(0.2), [[("2026 장비군별 개별 구현: 같은 단계, 다른 방식", {"bold": True, "color": BLUE})]], size=9)
    lw, sg = Inches(0.85), Inches(0.08)
    sw = (iw - lw - 3 * sg) / 3
    cx = [lx + pad + lw + sg + i * (sw + sg) for i in range(3)]
    for x, eq in zip(cx, ("CD-SEM", "Thickness", "Inspection")):
        mini(s, x, fy + Inches(0.24), sw, Inches(0.22), [eq], fill=INK, fc=WHITE)
    grid = [("화면 조작", ("소형 VLM", "Rule (PyAutoGUI)", "Rule (PyAutoGUI)")),
            ("자동화 범위", ("Align Fail 대응", "의뢰 ~ Recipe 생성", "DRB Tuning (1 Tech)")),
            ("셋업 지식", ("DB 없음", "DB 없음", "RAG DB"))]
    for k, (label, cells) in enumerate(grid):
        y = fy + Inches(0.5 + 0.26 * k)
        text(s, lx + pad, y, lw, Inches(0.22), [[(label, {"bold": True})]], size=9, anchor=B.MSO_ANCHOR.MIDDLE)
        for x, v in zip(cx, cells):
            if v == "DB 없음":
                mini(s, x, y, sw, Inches(0.22), [v], fill=WHITE, fc=SUB, bold_first=False, line=LINE)
            elif v == "RAG DB":
                mini(s, x, y, sw, Inches(0.22), [v], fill=B.ORANGE, fc=WHITE)
            else:
                mini(s, x, y, sw, Inches(0.22), [v], bold_first=False)
    text(s, lx + pad, fy + Inches(1.3), iw, Inches(0.2),
         [[("같은 단계를 장비군마다 따로 구현, 셋업 지식 DB는 Inspection뿐", {"color": B.ORANGE, "bold": True})]], size=9)
    text(s, lx + pad, COL_Y + FIG_Y + Inches(1.52), iw, Inches(0.8), sec_paras([("2027 과제 목표", [
        "!ARC 현장 투입과 공통 플랫폼으로 MI Recipe 업무 개선",
        "1차 장비군(CD, THK, INS) ARC 단계적 현장 투입",
        "공통 플랫폼 기반 Recipe Setup 지식 자산화"])]),
        size=size, gap=0.15, spacing=1.0)

    # 오른쪽: 추진 전략 + 그림(공통 플랫폼 순환, 제안서 '핵심 개발 방향'의 그림) + 기대효과
    fy = COL_Y + FIG_Y  # 왼쪽 그림 머리말과 같은 높이 (좌우 그림의 머리말, 설명 줄 기준선을 맞춤)
    frame(s, rx, cw, "추진 전략 / 기대효과")
    text(s, rx + pad, COL_Y + Inches(0.6), iw, Inches(1.6), sec_paras([("추진 전략", [
        "**CD, THK, INS 장비군별 ARC에 필요한 Workflow 구성 → 단위 작업화**: 단계적 현장 투입 (__엔지니어 모니터링__ 필요)",
        "**ARC TF 운영을 통한 공통 플랫폼 구축**: 엔지니어 작업에서 절차, 노하우를 추출해 __Workflow DB로 축적__, 생성형 AI와 Rule, CV, ML/DL을 결합한 __하이브리드 실행 엔진__으로 수행"])]),
        size=size, gap=0.15, spacing=1.0)
    platform_cycle(s, rx + pad, fy, iw)
    ey = COL_Y + FIG_Y + Inches(1.52)
    text(s, rx + pad, ey, iw, Inches(0.7), sec_paras([("기대효과", [
        "**MI 구성원**: 핵심계측기술 확보 중심의 MI 업무 환경 제공, Recipe Setup 노하우의 __지식 자산화__로 2028 보조와 2029 자율 단계의 기반",
        "**고객 (TD/공정)**: 선제적 & 품질 일관성 확보된 지능화된 MI 기술력 제공"])]),
        size=size, gap=0.15, spacing=1.0)
    yw = int((iw - Inches(1.9)) / 4)
    t = table(s, TARGET, rx + pad, ey + Inches(0.7), [Inches(1.9)] + [yw] * 4, size=9, row_h=Inches(0.17), bold_col0=True)
    for r in t.rows:
        for j, c in enumerate(r.cells):
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = B.MSO_ANCHOR.MIDDLE
            if j:
                c.text_frame.paragraphs[0].alignment = B.PP_ALIGN.CENTER


def s_kpi():
    s = slide("2027 KPI 목표와 중점 추진 과제",
              "2개 전략, 2개 과제, **7개 KPI**로 2027-06, 09, 12 세 차례 점검")
    rows = [("전략", "중점 추진 과제", "KPI (정량)", "2027 목표", "추진 기간"),
            ("CD, THK, INS 장비군별 ARC에 필요한 Workflow 구성 → 단위 작업화", "1. 1차 장비군 ARC 단계적 현장 투입", "CD-SEM Align Fail 자동 대응 Agent 투입", "R3 CD-SEM 전체 (현 26대)", "2027-01 ~ 09"),
            ("", "", "Thickness 의뢰 Recipe 자동 생성 비율 (Film 10 layer 이하)", "90% 이상", "2027-01 ~ 09"),
            ("", "", "Inspection (BF) ARC 적용", "ARC 파이프라인 구축 및 RCP 최적화에 ARC 적용", "2027-01 ~ 09"),
            ("ARC TF 운영을 통한 공통 플랫폼 구축", "2. 공통 플랫폼 기반 Recipe Setup 지식 자산화", "셋업 Workflow 지식 DB 등록", "1차 장비군 10건 이상", "2027-01 ~ 12"),
            ("", "", "단위 작업 Agent 수행 성공 (Eng'r 수정 없이 완료)", "90% 이상 (간단한 작업, 유형별 20회 이상 시행)", "2027-07 ~ 12"),
            ("", "", "공통 플랫폼 베타 운영", "1차 장비군 Eng'r PC 운영", "2027-01 ~ 06"),
            ("", "", "2차 장비군 합류 (장비별 코드 없이)", "<확인: N>개 장비군", "2027-07 ~ 12")]
    widths = [Inches(1.9), Inches(2.4), Inches(3.4), Inches(2.8), W - 2 * M - Inches(10.5)]
    t = table(s, rows, M, COL_Y, widths, size=13, row_h=Inches(0.5), bold_col0=True, border=True, col0_color=INK)
    # 같은 전략, 같은 과제 칸은 합침. 과제 2는 지식 자산화와 공통 플랫폼을 합친 것, 진척 관리는 과제가 아니라 KPI 보조 지표 (2026-12-08)
    for col, spans in ((0, ((1, 3), (4, 7))), (1, ((1, 3), (4, 7)))):
        for r0, r1 in spans:
            t.cell(r0, col).merge(t.cell(r1, col))
            t.cell(r0, col).vertical_anchor = B.MSO_ANCHOR.MIDDLE
    for r in range(1, 8):  # 합친 칸 바탕은 과제 단위로 맞춤
        for col in (0, 1):
            c = t.cell(r, col)
            c.fill.solid()
            c.fill.fore_color.rgb = B.MIST


# 과제 진척률 (2027~2029). 진척률 = 달성한 단계 목표의 누적 비중 (과제별 2029 = 100%), 종합 = 두 과제 평균.
# 비중은 계획(안)이고 2027-07 현재 자동화 수준 측정 결과 확정 때 조정 (2026-12-07)
PROGRESS = [
    ("1. 1차 장비군 ARC 단계적 현장 투입", [
        (15, "모니터링 하 제한 투입 (장비 <N>대, Recipe 유형 한정)"), (30, "검증된 범위만 장비, 유형 확대"),
        (60, "보조: 모니터링 축소, Agent 개입 범위 2027 측정치 대비 <N>배"), (100, "자율: 1차 장비군 ARC 적용 비율 90% 이상")]),
    ("2. 공통 플랫폼 기반 Recipe Setup 지식 자산화", [
        (20, "작업 녹화, Workflow 초안, 공통 플랫폼 베타"), (40, "Workflow 10건 이상 DB 등록, 간단한 단위 작업 무수정 완료 90%, 2차 장비군 합류"),
        (70, "2차 장비군 지식화, 복잡한 단위 작업으로 고도화, 보조 기능 정식 운영"), (100, "지식 DB 기반 자율 셋업, 공정 장비 확장 검토")]),
]


# 과제 1 장비군별 단계 기준 (2026-12-08 사용자): 장비군마다 목표가 달라도 거치는 단계는 같으므로, 단계는 공통으로 두고
# 통과 기준만 장비군별로 둔다. 장비군 진척률 = 통과한 단계의 누적 비중, 과제 1 = 세 장비군 평균. 2028 보조, 2029 자율은 공통
STAGES = [("단계 (누적 비중, 시점)", "CD", "THK", "INS"),
          ("① Offline 검증 (5%)", "Offline 테스트 성공률 <확인>%",
           "Offline 생성 Recipe 무수정 승인 <확인>%", "BF ARC 파이프라인 Offline 구축, 시험"),
          ("② 제한 투입 (15%, 2027-06)", "모니터링 하 R3 <N>대 투입",
           "대상 의뢰 일부 인라인 생성 (승인 후 적용)", "<N>개 디바이스 RCP 최적화에 ARC 적용"),
          ("③ 2027 목표 (25%, 2027-09)", "R3 CD-SEM 전체 (현 26대) 투입", "Film 10 layer 이하 의뢰 90% 이상 자동화",
           "RCP 최적화 작업에 ARC 적용 (범위 <확인>)"),
          ("④ 범위 확대 (30%, 2027-12)", "검증된 범위만 장비, Recipe 유형 확대 (장비군별 범위 <확인>)", "", "")]


def s_progress():
    s = slide("추진 지표: 과제 진척률 (2027~2029)",
              "2027 지식 자산화 → 2028 보조 → 2029 자율, **2029 진척률 100%**")
    avg = [round(sum(r[1][i][0] for r in PROGRESS) / len(PROGRESS)) for i in range(4)]
    rows = [("중점 추진 과제", "2027-06", "2027-12", "2028", "2029")]
    rows += [(name,) + tuple(f"{p}%" for p, _ in steps) for name, steps in PROGRESS]
    rows += [("종합 진척률 (두 과제 평균)",) + tuple(f"{a}%" for a in avg)]
    widths = [Inches(2.6)] + [B.Emu(int((W - 2 * M - Inches(2.6)) / 4))] * 4
    # 아래에 과제 1 단계 기준 표를 두므로 행을 낮춤 (단계 설명 10pt)
    hs = [Inches(0.32), Inches(0.7), Inches(0.7), Inches(0.34)]
    t = table(s, rows, M, COL_Y, widths, size=12, row_h=Inches(0.6), bold_col0=True,
              shade=lambda r: r[0].startswith("종합"))
    for r, hh in zip(t.rows, hs):
        r.height = hh
        for c in r.cells:
            c.vertical_anchor = B.MSO_ANCHOR.MIDDLE
    o = box(s, M, COL_Y, sum(widths, Inches(0)), sum(hs, Inches(0)), fill=WHITE, line=INK)  # 표 바깥선 (table(border=True)는 행 높이가 같을 때만 맞음)
    o.fill.background(); o.line.width = B.Pt(1.25)
    for i, (_, steps) in enumerate(PROGRESS, start=1):  # 칸마다 진척률(굵게) + 그 시점 단계 목표
        for j, (p, what) in enumerate(steps, start=1):
            tf = t.cell(i, j).text_frame
            tf.paragraphs[0].runs[0].font.bold = True
            tf.paragraphs[0].runs[0].font.color.rgb = BLUE
            q = tf.add_paragraph()
            for part, opt in split_tbd([(what, {})]):
                r = q.add_run(); r.text = part
                r.font.name, r.font.size = B.FONT, B.Pt(10)
                r.font.color.rgb = B.TBD if "<" in part else INK

    # 과제 1 장비군별 단계 기준 표
    y2 = COL_Y + sum(hs, Inches(0)) + Inches(0.12)
    text(s, M, y2, W - 2 * M, Inches(0.26), [[("과제 1 장비군별 단계 기준  ", {"bold": True, "color": BLUE}),
                                              ("단계는 공통, 통과 기준은 장비군별 목표에 맞춤", {"color": SUB})]], size=12)
    sw = [Inches(2.6)] + [B.Emu(int((W - 2 * M - Inches(2.6)) / 3))] * 3
    shs = [Inches(0.3)] * 5  # 칸마다 한 줄 (10pt, 안쪽 여백 0.08): 글 폭을 칸 안쪽 95% 안에 맞춤
    ty = y2 + Inches(0.3)
    t2 = table(s, STAGES, M, ty, sw, size=10, row_h=Inches(0.3), bold_col0=True,
               shade=lambda r: r[0].startswith("③"))  # 2027 목표(9월) 단계 강조
    for r, hh in zip(t2.rows, shs):
        r.height = hh
        for c in r.cells:
            c.vertical_anchor = B.MSO_ANCHOR.MIDDLE
            c.margin_left = c.margin_right = Inches(0.08)
    for i in range(1, len(STAGES)):  # <확인>, <N> 자리만 빨강 (table() 은 칸 전체를 칠함)
        for j in range(1, 4):
            p = t2.cell(i, j).text_frame.paragraphs[0]
            hl = STAGES[i][0].startswith("③")
            runs = [(r.text, {}) for r in p.runs]
            for r in list(p.runs):
                p._p.remove(r._r)
            for part, _ in split_tbd(runs):
                r = p.add_run(); r.text = part
                r.font.name, r.font.size, r.font.bold = B.FONT, B.Pt(10), hl
                r.font.color.rgb = B.TBD if "<" in part else INK
    m = t2.cell(4, 1)
    m.merge(t2.cell(4, 3))  # ④ 는 세 장비군 공통
    m.text_frame.paragraphs[0].alignment = B.PP_ALIGN.CENTER
    o = box(s, M, ty, sum(sw, Inches(0)), sum(shs, Inches(0)), fill=WHITE, line=INK)
    o.fill.background(); o.line.width = B.Pt(1.25)

    text(s, M, ty + sum(shs, Inches(0)) + Inches(0.1), W - 2 * M, Inches(0.5), [
        [("산정 방식  ", {"bold": True, "color": BLUE})] + runs_of("장비군 진척률 = 통과한 단계의 __누적 비중__, 과제 1 = 세 장비군 평균 (예: CD ③, THK ②, INS ③ → 22%), 종합 = 두 과제 평균"),
        [("판정, 확정  ", {"bold": True, "color": BLUE})] + split_tbd(runs_of("단계 통과는 담당 엔지니어가 확인해 월간 보고. 기준 수치 <확인>은 2027-01 말, 비중은 계획(안)으로 **2027-07** 측정 결과와 함께 조정"))],
        size=12, gap=0.25)


FIG_TOP = Inches(5.45)  # 과제 1, 2 장: 두 패널의 글 아래 남는 자리 (컬럼 안 시각 자료)


def progress_chart(s, i):
    """왼쪽 패널 아래: 과제 진척률 목표 막대 차트 (PROGRESS 의 누적 비중, PowerPoint 에서 고칠 수 있는 차트)"""
    x, w = col_x(0, gap=Inches(0.4))
    fig_title(s, x, FIG_TOP, w, "과제 진척률 목표 (계획안, 단계 목표 달성 기준)")
    data = CategoryChartData()
    data.categories = ["2027-06", "2027-12", "2028", "2029"]
    data.add_series("진척률", [p for p, _ in PROGRESS[i][1]])
    ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, x, FIG_TOP + Inches(0.2), w, Inches(1.05), data).chart
    ch.has_legend = ch.has_title = False
    ch.font.size, ch.font.name = B.Pt(B.NOTE), B.FONT
    plot = ch.plots[0]
    plot.gap_width = 120
    plot.has_data_labels = True
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = '0"%"', False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    fill = plot.series[0].format.fill
    fill.solid()
    fill.fore_color.rgb = B.DARK
    ch.value_axis.visible = ch.value_axis.has_major_gridlines = False
    ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0, 125  # 100% 막대 위에 값 글자 자리
    ch.category_axis.format.line.color.rgb = B.GRAY


def gantt(s, rows, marks):
    """오른쪽 패널 아래: 2027 월 단위 일정 막대. rows = [(이름, 시작월, 끝월, 강조)], marks = [(월, 글)] 은 그 달 끝의 목표 표시(주황)"""
    x, w = col_x(1, gap=Inches(0.4))
    fig_title(s, x, FIG_TOP, w, "2027 추진 일정 (월)")
    mw = w / 12
    for m in range(12):
        text(s, x + m * mw, FIG_TOP + Inches(0.22), mw, Inches(0.16), str(m + 1), size=B.NOTE, color=SUB, align=B.PP_ALIGN.CENTER)
    for k, (name, a, b_, strong) in enumerate(rows):
        mini(s, x + (a - 1) * mw + Inches(0.02), FIG_TOP + Inches(0.42 + 0.28 * k), (b_ - a + 1) * mw - Inches(0.04), Inches(0.24),
             [name], fill=INK if strong else SILVER, fc=WHITE if strong else INK)
    for m, label in marks:
        text(s, x, FIG_TOP + Inches(0.42 + 0.28 * len(rows)), m * mw, Inches(0.2),
             [[(label + " ▲", {"bold": True, "color": B.ORANGE})]], size=B.NOTE, align=B.PP_ALIGN.RIGHT)


def s_task1():
    # 2026-12-08: 생산라인 투입이라 보수적으로. 엔지니어 모니터링 하에 제한 투입 후 검증된 범위만 확대
    s = slide("과제 1: 1차 장비군 ARC 단계적 현장 투입",
              "생산라인 투입은 엔지니어 모니터링 하에 **제한적 투입 후 검증 범위 확대**")
    two_panels(s, [
        ("선정 배경", [
            "신규 Device 투입, Scheme 변경, 공정 변경점마다 계측 Solution Setup을 __Manual로 대응__",
            "CD, Thickness, Inspection 모두 ARC 기능을 갖췄으나 __Offline 테스트, 일부 Tech 대상__에 머묾",
            "실제 생산라인 투입이라 Recipe 오류가 __측정 결과에 직접 영향__, 조심스러운 투입 필요"]),
        ("과제 목표 (정량)", [
            "**CD-SEM**: Align Fail 자동 대응 Agent __투입__ (R3 CD-SEM 전체, 현 26대)",
            "**Thickness**: Film 10 layer 이하 의뢰 Recipe __90% 이상 자동 생성__ (엔지니어 검토 후 적용)",
            "**Inspection (BF)**: __ARC 파이프라인 구축__ 및 RCP 최적화에 ARC 적용 (엔지니어 승인 후 반영)"]),
        ("과제 목표 (정성)", [
            "생산 영향 없이 장비군별 ARC가 현장에서 쓰이는 사례 확보"])],
        [
        ("추진 방향: 3단계 투입", [
            "**① 단위 작업 자동화**: Recipe Copy, Parameter 추가, 삭제 등 __간단한 단위 작업부터__ 자동화하고 검증",
            "**② 제한적 투입 (엔지니어 모니터링)**: 장비 <확인: N>대, 대상 Recipe 유형 한정",
            "**③ 검증 범위 확대**: __검증된 범위만__ 장비, Recipe 유형 확대. 엔지니어 승인과 즉시 중단은 모든 단계에 유지"]),
        ("기대효과", [
            "**정량**: Align Fail 알람 뒤 장비 대기 <확인> 단축, Thickness Film 10 layer 이하 의뢰건 90% 이상 매뉴얼 Recipe 작성 불필요",
            "**정성**: 생산 영향 없이 ARC 실효성 확인, 엔지니어의 반복 대응 감소"]),
        ("추진 기간", [
            "단위 작업 자동화, 제한적 투입 2027-01 ~ 09 (장비군별 목표 9월), 검증 범위 확대 2027-10 ~ 12"])])
    progress_chart(s, 0)
    gantt(s, [("단위 작업 자동화, 제한적 투입", 1, 9, True), ("검증 범위 확대", 10, 12, False)], [(9, "장비군별 목표 (9월)")])


def s_task2():
    # 2026-12-08: 지식 자산화와 공통 플랫폼은 목적과 수단 관계라 한 과제로 합침
    s = slide("과제 2: 공통 플랫폼 기반 Recipe Setup 지식 자산화",
              "엔지니어의 Setup 노하우를 **Workflow DB**로 축적, **하이브리드 공통 플랫폼**에서 실행")
    two_panels(s, [
        ("선정 배경", [
            "__장기적인 Recipe 작성 이력과 노하우 관리__ 필요: 기록 없이 개인 경험으로만 남아 인력 이동(TF 파견, 순환) 때마다 다시 파악",
            "장비군마다 화면 조작, 모델 운영, Workflow 작성을 개별로 풀어 __중복__",
            "지식 자산화가 선행되어야 __AI Agent가 Recipe 생성 가능__, 단일 기술로는 구현 어려움 (2026 Lesson Learned)"]),
        ("과제 목표 (정량)", [
            "1차 장비군 셋업 Workflow 10건 이상 __지식 DB 등록__, 단위 작업 엔지니어 수정 없이 완료 90% 이상 (유형별 20회 이상 시행)",
            "2027-06 공통 플랫폼 베타 (1차 장비군 엔지니어 PC), 2027-12 2차 장비군 <확인: N>개 합류"]),
        ("과제 목표 (정성)", [
            "셋업 절차를 __회사 지식 자산__으로 확보, 장비군 공통 ARC 개발 환경"])],
        [
        ("추진 방향", [
            "엔지니어 작업 녹화 → 절차, 노하우 추출 → 엔지니어 라벨링, 승인 → __Workflow DB 등록__",
            "생성형 AI(판단)와 Rule, CV, ML/DL(정밀 좌표, 검증)을 결합한 __하이브리드 실행 엔진__, 엔지니어 PC 설치형, 엔지니어 승인과 즉시 중단",
            "단위 작업은 2027 __간단한 작업__(Recipe Copy, Parameter 추가, 삭제)부터 시작, 2028 __복잡한 작업__(Recipe 이미지 재등록 등)으로 점차 고도화"]),
        ("기대효과", [
            "**정량**: 새 장비군 적용 시 __장비별 코드 개발 0건__. 시간 효과는 2028 보조 단계부터 측정",
            "**정성**: Recipe 작성 이력과 노하우가 DB에 남아 __담당자가 바뀌어도 바로 활용__, 장비군 중복 개발 제거"]),
        ("추진 기간", [
            "녹화와 베타 2027-01 ~ 06, 지식화와 2차 합류 2027-07 ~ 12"])])
    progress_chart(s, 1)
    gantt(s, [("녹화와 공통 플랫폼 베타", 1, 6, True), ("지식화와 2차 장비군 합류", 7, 12, False)],
          [(6, "베타 (6월)"), (12, "2차 장비군 합류 (12월)")])


B.DECKS["kpi"] = ("arc-tf-kpi.pptx", [s_cover, s_status, s_review, s_summary, s_plan, s_direction, s_kpi, s_progress, s_task1, s_task2])

if __name__ == "__main__":
    B.build("kpi")
