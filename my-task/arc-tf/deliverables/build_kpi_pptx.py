"""2027 ARC 중점 추진 과제와 KPI deck (arc-tf-kpi.pptx).

원본은 my-task/arc-tf/09-kpi-2027.md. 장표 내용은 여기 직접 적혀 있어 .md 를 고치면 손으로 맞춘다.
배치, 색, 글꼴 helper 는 build_pptx.py 것을 그대로 쓴다.
    python my-task/arc-tf/deliverables/build_kpi_pptx.py
"""
import re

import build_pptx as B
from build_pptx import BLUE, INK, LINE, M, SILVER, SUB, WHITE, W, Inches, column, runs_of, slide, table, text, box

COL_Y = B.COL_Y
COL_H = B.SRC_BOTTOM - B.COL_Y  # build 가 BODY_TOP~BODY_BOTTOM 으로 늘린다


def panel(s, x, y, w, h, head, sections, strong=False, size=13):
    """머리줄 + 소제목별 글머리 목록. sections: [(소제목, [항목])]. 항목이 '!' 로 시작하면 줄 전체 강조(최종 목표)."""
    box(s, x, y, w, Inches(0.5), fill=INK if strong else SILVER)
    text(s, x + Inches(0.25), y, w - Inches(0.5), Inches(0.5), head, size=17, bold=True,
         color=WHITE if strong else INK, anchor=B.MSO_ANCHOR.MIDDLE)
    box(s, x, y + Inches(0.5), w, h - Inches(0.5), fill=WHITE, line=LINE)
    paras = []
    for sub, items in sections:
        paras.append([(sub, {"bold": True, "color": BLUE, "size": size + 1})])
        for t in items:
            if t.startswith("!"):
                paras.append([("▪ " + t[1:].replace("**", ""), {"bold": True, "underline": True})])
            else:
                paras.append([("▪ ", {"bold": True})] + split_tbd(runs_of(t)))
    text(s, x + Inches(0.25), y + Inches(0.65), w - Inches(0.5), h - Inches(0.8), paras, size=size, gap=0.35, spacing=1.1)


def split_tbd(runs):
    """<확인> 자리만 빨강으로: text() 는 '<' 가 든 조각 전체를 빨강으로 칠하므로 조각을 나눈다."""
    return [(p, o) for t, o in runs for p in re.split(r"(<[^>]+>)", t) if p]


def two_panels(s, left, right, size=14, h=COL_H):
    gap = Inches(0.4)
    cw = (W - 2 * M - gap) / 2
    panel(s, M, COL_Y, cw, h, "문제점과 과제 목표", left, size=size)
    panel(s, M + cw + gap, COL_Y, cw, h, "추진 전략 / 기대효과", right, strong=True, size=size)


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


def s_review():
    s = slide("2026 과제 점검",
              "2026 목표는 장비군별 개별 진행에 머묾, 2027은 **장비군별 KPI**로 재설정")
    rows = [("2026 과제", "2026 목표", "진행 결과", "2027 반영"),
            ("1. 기반기술 Solution Agentic AI 환경 구축", "협업 조직 의뢰, Solution 제공, 결과 회신 자동화",
             "Thickness 의뢰부터 Recipe 생성까지 ARC Pipeline, Inspection 의뢰서 DB화. 장비군 공통 환경은 미구축", "과제 2 (공통 플랫폼 기반)"),
            ("2. AI Agent MI 장비 ARC 개발", "CD-SEM 계측 Solution 1개 제품 Setup 자동화 30%",
             "Align Fail 자동 대응 Agent Offline 테스트 중. 자동화 비율 기준선 미측정", "과제 1 장비군별 목표로 재설정"),
            ("3. MI Recipe 생성 업무 환경 개선", "단계별 자동화, Data 이상 유무 판정 지능화",
             "장비군별 개별 자동화 (CD Align Fail, Thickness Pipeline, Inspection DRB Tuning). Data 이상 판정 <확인: 진행 여부>", "과제 1, 2"),
            ("4. MI ARC 진척 점검과 진척률 관리", "주요 BP사 TRA*로 자동화 적용, 진척률 관리",
             "BP사 합류는 장비군별 선택으로 정리 (합류 시 개발 속도 저하). RCS 녹화 영상 다운로드 구현", "과제 3으로 유지 (기준선 측정 기반 진척 관리)")]
    table(s, rows, M, COL_Y, [Inches(2.9), Inches(2.9), Inches(4.2), W - 2 * M - Inches(10.0)],
          size=14, row_h=Inches(0.85), bold_col0=True, border=True, col0_color=INK)
    text(s, M, COL_Y + Inches(0.85 * 5 + 0.04), W - 2 * M, Inches(0.2),  # 용어 부연은 표 아래 오른쪽 작은 글자 (style-guide)
         "* TRA (Tech Roadmap Alignment): 자사와 BP사 간 기술 로드맵 조율", size=10, color=SUB, align=B.PP_ALIGN.RIGHT)


# 2027 중점 추진 과제 표: 실제 제출 장표 양식 (2026-12-08 사용자). 열 3개, 글자 9pt (내용이 길어서)
PLAN = [
    ("1. 1차 장비군 ARC 단계적 현장 투입", "(CD-SEM, Thickness, Inspection)",
     [("선정 배경", [
         "신규 Device 투입, Scheme 변경, 공정 변경점 발생 시 계측 Solution Setup을 Manual로 대응. 2026 CD-SEM 계측 Solution Setup 자동화 시범 추진",
         "2026 목표(CD-SEM Setup 자동화 30%) 대비 Offline 테스트 단계, 자동화 비율 기준선 미측정",
         "생산라인에 들어가는 Recipe이므로 오동작 영향이 큼, 현재는 단계마다 엔지니어 개입"]),
      ("추진 방향", [
         "3단계 투입: ① Shadow 제안 (Agent 제안과 엔지니어 판단 비교) ② 제한 투입 (장비 <확인: N>대, Recipe 유형 한정) ③ 검증된 범위만 장비, 유형 확대",
         "엔지니어 모니터링 하 운영, Recipe 저장은 엔지니어 승인"])],
     [("정량", [
         "CD-SEM Align Fail 자동 대응 Agent 모니터링 하 시범 투입 <확인: N>대",
         "Thickness 의뢰 Recipe 자동 생성 비율 90% 이상 (Film 10 layer 이하)",
         "Inspection ARC Optical 장비군 전체 적용"]),
      ("정성", ["생산라인 투입 검증 절차 확립, 2028 보조 단계 기반"])]),
    ("2. 공통 플랫폼 기반 Recipe Setup 지식 자산화", "",
     [("선정 배경", [
         "MI 엔지니어 순환 TF 파견 정책(고년차 위주)으로 Recipe Setup 노하우 유지 어려움. 지식 DB는 Inspection(RAG)에만 있음",
         "검사계측 의뢰부터 Wafer Alignment, ROI 설정, Para 설정, Data 검증, Recipe 수정까지 Manual 진행, 장비군별 개별 자동화로 화면 조작, 모델 운영 중복",
         "2026 Lesson Learned: 작업 방식을 지식 자산화(DB)해야 생성형 AI 모델이 활용 가능, 단일 기술로는 ARC 구현 어려움"]),
      ("추진 방향", [
         "엔지니어 평소 작업 녹화 → 절차, 노하우, 결정 지점 추출 → 엔지니어 라벨링, 승인 → Workflow DB 등록, 단계별 자동화로 반복 업무 고도화",
         "공통 플랫폼 사내 개발: Rule 기반 자동화, CV, ML/DL과 생성형 AI의 역할 분담(하이브리드 실행 엔진), 장비별 코드 없이 장비군 합류"])],
     [("정량", [
         "셋업 Workflow 지식 DB 등록 1차 장비군 <확인: N>건",
         "단위 작업 Agent 수행 성공 비율 <X>%",
         "공통 플랫폼 베타 1차 장비군 엔지니어 PC 운영, 2차 장비군 <확인: N>개 합류"]),
      ("정성", ["노하우의 회사 자산화, 저년차 엔지니어 Setup 품질 보완, 장비군 중복 개발 제거"])]),
    ("3. MI ARC 진척 점검과 진척률 관리", "(2026 과제 유지)",
     [("선정 배경", [
         "2026 진척률 관리 목표 대비 자동화 비율 기준선 미측정, 진척을 수치로 확인할 수 없음",
         "BP사 합류는 장비군별 선택이고 합류 시 개발 속도 저하, 장비군별 진행 방식에 맞춘 점검 필요"]),
      ("추진 방향", [
         "장비군별 자동화 비율 기준선 측정 (2027-02, 08) 후 2028~2029 목표 2027-07 확정",
         "과제 진척률 반기 점검 (2027-06, 12), 플랫폼 실행 로그로 자동화 비율 집계",
         "BP사 합류 장비군은 BP사와 적용 대상 Model 선정 후 TRA로 ARC 업무 Sequence별 자동화 진척 관리"])],
     [("정량", [
         "자동화 비율 기준선 측정 2회, 2028~2029 목표 확정",
         "종합 과제 진척률 40% @2027-12"]),
      ("정성", ["진척 관리 기준 확립, 장비군별 추진 상황의 객관적 비교"])]),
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
        out += [[("▪ " + t, {})] for t in items]
    return out


def s_plan():
    s = slide("2027 중점 추진 과제",
              "2026 과제를 **3개 과제**로 재편 (진척 관리는 유지), 정량, 정성 **2027 목표** 설정")
    rows = [("과제명", "선정 배경 및 추진 방향", "2027 목표")] + [("", "", "")] * len(PLAN)
    widths = [Inches(2.3), Inches(6.2), W - 2 * M - Inches(8.5)]
    hs = [Inches(0.35)] + [Inches(1.42)] * len(PLAN)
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
    # KPI 요약표: 중점 추진 과제보다 상위 관리용 (2026-12-08 사용자 양식). 2026 KPI(MI 장비 ARC 적용 15% 이상 @12월) 미달이라 보수적으로
    s = slide("2027 KPI 요약",
              "2026 적용 비율 목표에서 **우선 3종 생산라인 적용**으로 범위를 좁혀 보수적 설정")
    rows = [("구분", "KPI", "비중", "2027 목표", "목표 설정 근거"), ("", "", "", "", "")]
    widths = [Inches(1.3), Inches(2.5), Inches(0.9), Inches(3.6), W - 2 * M - Inches(8.3)]
    t = table(s, rows, M, COL_Y, widths, size=12, row_h=Inches(2.6))
    t.rows[0].height = Inches(0.4)
    cells = [
        [[("<확인: 구분>", {"bold": True})]],
        [[("계측/분석 장비 Setup 자동화 Agent", {"bold": True})], [("ARC Agentic AI (AI/DT)", {})]],
        [[("15%", {"bold": True, "color": BLUE})]],
        [[("주요 MI 장비 27종 중 3종 ARC 생산라인 적용 @12월 (80점)", {"bold": True})],
         [("▪ 대상: Thickness, DarkField, CD-SEM", {})],
         [("▪ 적용 기준: 엔지니어 모니터링 하 투입, Recipe 저장은 엔지니어 승인", {})],
         [("▪ 보조 지표: ARC 과제 진척률 40% @12월", {})]],
        [[("2026 목표 미달", {"bold": True, "color": BLUE})],
         [("▪ MI 장비 ARC 적용 15% 이상 목표 대비 장비군별 개별 진행, Offline 테스트 단계에 머묾", {})],
         [("범위 축소", {"bold": True, "color": BLUE})],
         [("▪ 2026 우선 적용 장비(THK, DarkField)에 CD-SEM을 더한 3종 (27종 중 약 11%)", {})],
         [("보수적 투입", {"bold": True, "color": BLUE})],
         [("▪ 생산라인 Recipe이므로 제한 투입 후 검증된 범위만 확대", {})],
         [("▪ 공통 플랫폼 기반 지식 자산화로 2028 이후 확장 기반 (진척률 2029 100%)", {})]],
    ]
    for j, paras in enumerate(cells):
        cell_paras(t.cell(1, j), paras, size=12)
        t.cell(1, j).vertical_anchor = B.MSO_ANCHOR.MIDDLE
    o = box(s, M, COL_Y, sum(widths, Inches(0)), Inches(3.0), fill=WHITE, line=INK)  # 표 바깥선
    o.fill.background(); o.line.width = B.Pt(1.25)
    text(s, M, COL_Y + Inches(3.2), W - 2 * M, Inches(0.5), [
        [("참고 2026  ", {"bold": True, "color": SUB})] + [("목표 \"Metrology & Inspection 장비 ARC 적용 15% 이상 @12월 (80점)\", "
                                                        "근거 \"주요 MI 장비 27종 대상 중 ARC를 통해 THK, DarkField 장비 우선 적용\"", {"color": SUB})]], size=11)


def sec_paras(sections, size):
    """소제목별 글머리 목록 문단. 항목이 '!' 로 시작하면 줄 전체 강조"""
    paras = []
    for sub, items in sections:
        paras.append([(sub, {"bold": True, "color": BLUE, "size": size + 1})])
        for t in items:
            if t.startswith("!"):
                paras.append([("▪ " + t[1:].replace("**", ""), {"bold": True, "underline": True})])
            else:
                paras.append([("▪ ", {"bold": True})] + split_tbd(runs_of(t)))
    return paras


def frame(s, x, w, head, strong=False):
    """머리줄 + 테두리 칸 (본문은 호출한 쪽이 y 를 정해 채움)"""
    box(s, x, COL_Y, w, Inches(0.5), fill=INK if strong else SILVER)
    text(s, x + Inches(0.25), COL_Y, w - Inches(0.5), Inches(0.5), head, size=17, bold=True,
         color=WHITE if strong else INK, anchor=B.MSO_ANCHOR.MIDDLE)
    box(s, x, COL_Y + Inches(0.5), w, COL_H - Inches(0.5), fill=WHITE, line=LINE)


def mini(s, x, y, w, h, lines, fill=B.MIST, fc=INK, size=9, bold_first=True):
    """그림용 작은 상자 (9pt)"""
    box(s, x, y, w, h, fill=fill, shape=B.MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
    paras = [[(t, {"bold": bold_first and k == 0, "color": fc if (k == 0 or fc == WHITE) else SUB})] for k, t in enumerate(lines)]
    text(s, x + Inches(0.03), y, w - Inches(0.06), h, paras, size=size, align=B.PP_ALIGN.CENTER,
         anchor=B.MSO_ANCHOR.MIDDLE, spacing=1.0, gap=0.05)


def s_direction():
    # 제출 장표 양식 (2026-12-08): 본문 11pt, 그림은 컬럼 안에 9pt
    s = slide("2027 ARC 추진 방향",
              "장비군별 ARC 성과를 이어가며 **공통 플랫폼을 통한 Recipe Setup 지식 자산화** 병행")
    gap = Inches(0.4)
    cw = (W - 2 * M - gap) / 2
    pad, size = Inches(0.25), 11
    lx, rx = M, M + cw + gap
    iw = cw - 2 * pad

    # 왼쪽: 문제점 + 그림(장비군별 개별 구현) + 2027 과제 목표
    frame(s, lx, cw, "문제점과 과제 목표")
    text(s, lx + pad, COL_Y + Inches(0.6), iw, Inches(1.6), sec_paras([("문제점", [
        "**장비군별 개별 추진**: CD, Thickness, Inspection 각자 ARC 진행. 화면 조작, 모델 운영, Workflow 작성 __중복__",
        "**노하우 유지 어려움**: MI 엔지니어 순환 TF 파견 정책으로 __Recipe Setup 품질 유지 어려움__ (고년차 위주 파견)",
        "**2026 목표 미달**: CD-SEM Setup 자동화 30% 목표 대비 Offline 테스트 단계, __자동화 비율 기준선 미측정__"])], size),
        size=size, gap=0.25, spacing=1.05)
    fy = COL_Y + Inches(2.1)
    text(s, lx + pad, fy, iw, Inches(0.2), [[("2026 장비군별 개별 구현", {"bold": True, "color": BLUE})]], size=9)
    sg = Inches(0.15)
    sw = (iw - 2 * sg) / 3
    for i, eq in enumerate(("CD-SEM", "Thickness", "Inspection")):
        x = lx + pad + i * (sw + sg)
        mini(s, x, fy + Inches(0.24), sw, Inches(0.24), [eq], fill=INK, fc=WHITE)
        for k, part in enumerate(("화면 조작", "모델 운영", "Workflow 작성")):
            mini(s, x, fy + Inches(0.52 + 0.24 * k), sw, Inches(0.2), [part], bold_first=False)
    text(s, lx + pad, fy + Inches(1.24), iw, Inches(0.2),
         [[("같은 기능을 장비군마다 따로 구현, 고년차 파견 시 노하우도 함께 이동", {"color": B.ORANGE, "bold": True})]], size=9)
    text(s, lx + pad, COL_Y + Inches(3.7), iw, Inches(0.8), sec_paras([("2027 과제 목표", [
        "!1차 장비군 ARC 단계적 현장 투입, 공통 플랫폼 기반 Recipe Setup 지식 자산화, 기준선 기반 진척 관리"])], size),
        size=size, gap=0.25, spacing=1.05)

    # 오른쪽: 추진 전략 + 그림(전략 2 흐름) + 기대효과
    frame(s, rx, cw, "추진 전략 / 기대효과", strong=True)
    text(s, rx + pad, COL_Y + Inches(0.6), iw, Inches(1.6), sec_paras([("추진 전략", [
        "**전략 1 장비군별 성과 확보**: 진행 중인 CD, Thickness, Inspection ARC를 엔지니어 모니터링 하에 __단계적 현장 투입__",
        "**전략 2 공통 플랫폼을 통한 Recipe Setup 지식 자산화**: 엔지니어 작업에서 절차, 노하우를 추출해 __Workflow DB로 축적__, 생성형 AI와 Rule, CV, ML/DL을 결합한 __하이브리드 실행 엔진__으로 수행"])], size),
        size=size, gap=0.25, spacing=1.05)
    text(s, rx + pad, fy, iw, Inches(0.2), [[("전략 2 흐름", {"bold": True, "color": BLUE})]], size=9)
    steps = [(["작업 녹화", "평소 작업 그대로"], B.MIST, INK),
             (["절차, 노하우 추출", "라벨링, 승인"], B.MIST, INK),
             (["Workflow DB", "지식 자산"], INK, WHITE),
             (["하이브리드 엔진", "생성형 AI + Rule, CV, ML/DL"], B.MIST, INK),
             (["Recipe 생성, 수정", "저장은 엔지니어 승인"], B.ORANGE, WHITE)]
    ag = Inches(0.17)
    nw = (iw - ag * (len(steps) - 1)) / len(steps)
    ny, nh = fy + Inches(0.3), Inches(0.75)
    for i, (lines, fill, fc) in enumerate(steps):
        x = rx + pad + i * (nw + ag)
        mini(s, x, ny, nw, nh, lines, fill=fill, fc=fc)
        if i:
            B.arrow(s, x - ag + Inches(0.02), ny + nh / 2, x - Inches(0.02), ny + nh / 2, color=SUB)
    text(s, rx + pad, fy + Inches(1.24), iw, Inches(0.2),
         [[("전략 1의 장비군별 노하우가 Workflow DB로 모여 다음 장비군에 재사용", {"color": B.ORANGE, "bold": True})]], size=9)
    text(s, rx + pad, COL_Y + Inches(3.7), iw, Inches(0.8), sec_paras([("기대효과", [
        "**정량**: 장비군별 목표 3건 달성, 단위 작업 Agent 수행 성공 비율 <X>%",
        "**정성**: 노하우의 __회사 자산화__, 2028 보조와 2029 자율 단계의 기반"])], size),
        size=size, gap=0.25, spacing=1.05)


def s_kpi():
    s = slide("2027 KPI 목표와 중점 추진 과제",
              "2개 전략, 3개 과제, **8개 KPI**로 2027-06, 2027-12 두 차례 점검")
    rows = [("전략", "중점 추진 과제", "KPI (정량)", "2027 목표", "추진 기간"),
            ("장비군별 성과 확보", "1. 1차 장비군 ARC 단계적 현장 투입", "CD-SEM Align Fail 자동 대응 Agent 모니터링 하 시범 투입", "<확인: 대상 장비 수>대", "2027-01 ~ 06"),
            ("", "", "Thickness 의뢰 Recipe 자동 생성 비율 (Film 10 layer 이하)", "90% 이상", "2027-01 ~ 06"),
            ("", "", "Inspection ARC 적용 범위", "Optical Inspection 장비군 전체", "2027-01 ~ 06"),
            ("공통 플랫폼을 통한 지식 자산화", "2. 공통 플랫폼 기반 Recipe Setup 지식 자산화", "셋업 Workflow 지식 DB 등록", "1차 장비군 <확인: N>건", "2027-01 ~ 12"),
            ("", "", "단위 작업 Agent 수행 성공 비율", "<X>%", "2027-07 ~ 12"),
            ("", "", "공통 플랫폼 베타 운영", "1차 장비군 엔지니어 PC 운영", "2027-01 ~ 06"),
            ("", "", "2차 장비군 합류 (장비별 코드 없이)", "<확인: N>개 장비군", "2027-07 ~ 12"),
            ("전략 1, 2 공통", "3. MI ARC 진척 점검과 진척률 관리", "자동화 비율 기준선 측정과 목표 확정", "기준선 2027-02, 08 (목표 2027-07 확정)", "2027-01 ~ 08")]
    widths = [Inches(1.9), Inches(2.4), Inches(3.4), Inches(2.8), W - 2 * M - Inches(10.5)]
    t = table(s, rows, M, COL_Y, widths, size=13, row_h=Inches(0.5), bold_col0=True, border=True, col0_color=INK)
    # 같은 전략, 같은 과제 칸은 합침. 과제 2는 지식 자산화와 공통 플랫폼을 합친 것, 과제 3은 2026 과제 4 유지 (2026-12-08)
    for col, spans in ((0, ((1, 3), (4, 7))), (1, ((1, 3), (4, 7)))):
        for r0, r1 in spans:
            t.cell(r0, col).merge(t.cell(r1, col))
            t.cell(r0, col).vertical_anchor = B.MSO_ANCHOR.MIDDLE
    for r in range(1, 9):  # 합친 칸 바탕은 과제 단위로 맞춤
        for col in (0, 1):
            c = t.cell(r, col)
            c.fill.solid()
            c.fill.fore_color.rgb = B.MIST


# 과제 진척률 (2027~2029). 진척률 = 완료한 마일스톤의 누적 비중 (과제별 2029 = 100%), 종합 = 세 과제 평균.
# 비중은 계획(안)이고 2027-07 기준선 확정 때 조정 (2026-12-07)
PROGRESS = [
    ("1. 1차 장비군 ARC 단계적 현장 투입", [
        (15, "모니터링 하 제한 투입 (장비 <N>대, Recipe 유형 한정)"), (30, "검증된 범위만 장비, 유형 확대"),
        (60, "보조: 모니터링 축소, Agent 개입 범위 기준선 대비 <N>배"), (100, "자율: 1차 장비군 ARC 적용 비율 90% 이상")]),
    ("2. 공통 플랫폼 기반 Recipe Setup 지식 자산화", [
        (20, "작업 녹화, Workflow 초안, 공통 플랫폼 베타"), (40, "Workflow <N>건 DB 등록, 단위 작업 성공 <X>%, 2차 장비군 합류"),
        (70, "2차 장비군 지식화, 보조 기능 정식 운영"), (100, "지식 DB 기반 자율 셋업, 공정 장비 확장 검토")]),
    ("3. MI ARC 진척 점검과 진척률 관리", [
        (30, "1차 기준선 측정, 진척률 산정 기준 확정"), (50, "2차 기준선, 2028~2029 목표 확정"),
        (80, "실행 로그 기반 자동화 비율 월간 집계"), (100, "2029 목표 달성 평가, 확장 계획 수립")]),
]


def s_progress():
    s = slide("추진 지표: 과제 진척률 (2027~2029)",
              "2027 지식 자산화 → 2028 보조 → 2029 자율, **2029 진척률 100%**")
    avg = [round(sum(r[1][i][0] for r in PROGRESS) / len(PROGRESS)) for i in range(4)]
    rows = [("중점 추진 과제", "2027-06", "2027-12", "2028", "2029")]
    rows += [(name,) + tuple(f"{p}%" for p, _ in steps) for name, steps in PROGRESS]
    rows += [("종합 진척률 (세 과제 평균)",) + tuple(f"{a}%" for a in avg)]
    widths = [Inches(2.6)] + [B.Emu(int((W - 2 * M - Inches(2.6)) / 4))] * 4
    hs = [Inches(0.42), Inches(0.95), Inches(0.95), Inches(0.95), Inches(0.5)]
    t = table(s, rows, M, COL_Y, widths, size=13, row_h=Inches(0.95), bold_col0=True,
              shade=lambda r: r[0].startswith("종합"))
    for r, hh in zip(t.rows, hs):
        r.height = hh
        for c in r.cells:
            c.vertical_anchor = B.MSO_ANCHOR.MIDDLE
    o = box(s, M, COL_Y, sum(widths, Inches(0)), sum(hs, Inches(0)), fill=WHITE, line=INK)  # 표 바깥선 (table(border=True)는 행 높이가 같을 때만 맞음)
    o.fill.background(); o.line.width = B.Pt(1.25)
    for i, (_, steps) in enumerate(PROGRESS, start=1):  # 칸마다 진척률(굵게) + 그 시점 마일스톤
        for j, (p, what) in enumerate(steps, start=1):
            tf = t.cell(i, j).text_frame
            tf.paragraphs[0].runs[0].font.bold = True
            tf.paragraphs[0].runs[0].font.color.rgb = BLUE
            q = tf.add_paragraph()
            for part, opt in split_tbd([(what, {})]):
                r = q.add_run(); r.text = part
                r.font.name, r.font.size = B.FONT, B.Pt(12)
                r.font.color.rgb = B.TBD if "<" in part else INK
    text(s, M, COL_Y + sum(hs, Inches(0)) + Inches(0.15), W - 2 * M, Inches(0.6), [
        [("산정 방식  ", {"bold": True, "color": BLUE})] + runs_of("과제별 마일스톤의 __누적 비중__ (2029 = 100%), 종합은 세 과제 평균. 점검은 2027-06, 2027-12, 이후 연말"),
        [("확정 시점  ", {"bold": True, "color": BLUE})] + runs_of("비중은 계획(안), **2027-07** 기준선 확정 때 2028~2029 마일스톤 수치와 함께 조정")],
        size=13, gap=0.3)


def s_task1():
    # 2026-12-08: 생산라인 투입이라 보수적으로. 엔지니어 모니터링 하에 제한 투입 후 검증된 범위만 확대
    s = slide("과제 1: 1차 장비군 ARC 단계적 현장 투입",
              "생산라인 투입은 엔지니어 모니터링 하에 **제한 투입 후 단계적 확대**")
    two_panels(s, [
        ("선정 배경", [
            "신규 Device 투입, Scheme 변경, 공정 변경점마다 계측 Solution Setup을 __Manual로 대응__",
            "CD, Thickness, Inspection 모두 ARC 기능을 갖췄으나 __Offline 테스트, 일부 Tech 대상__에 머묾",
            "실제 생산라인 투입이라 Recipe 오류가 __측정 결과에 직접 영향__, 조심스러운 투입 필요"]),
        ("과제 목표 (정량)", [
            "**CD-SEM**: Align Fail 자동 대응 Agent __모니터링 하 시범 투입__ (<확인: 장비 수>대)",
            "**Thickness**: Film 10 layer 이하 의뢰 Recipe __90% 이상 자동 생성__ (엔지니어 검토 후 적용)",
            "**Inspection**: __Optical Inspection 장비군 전체__로 ARC 확장 (엔지니어 승인 후 적용)"]),
        ("과제 목표 (정성)", [
            "생산 영향 없이 장비군별 ARC가 현장에서 쓰이는 사례 확보"])],
        [
        ("추진 방향: 3단계 투입", [
            "**① Shadow 제안**: Agent는 제안만, 실행은 엔지니어",
            "**② 제한 투입**: 엔지니어 모니터링 하에 장비 <확인: N>대, 대상 Recipe 유형 한정",
            "**③ 단계적 확대**: __검증된 범위만__ 장비, Recipe 유형 확대. 엔지니어 승인과 즉시 중단은 모든 단계에 유지"]),
        ("기대효과", [
            "**정량**: Align Fail 알람 뒤 장비 대기 <확인> 단축, Thickness Film 10 layer 이하 의뢰건 90% 이상 매뉴얼 Recipe 작성 불필요",
            "**정성**: 생산 영향 없이 ARC 실효성 확인, 엔지니어의 반복 대응 감소"]),
        ("추진 기간", [
            "Shadow, 제한 투입 2027-01 ~ 06, 단계적 확대 2027-07 ~ 12"])], size=13)


def s_task2():
    # 2026-12-08: 지식 자산화와 공통 플랫폼은 목적과 수단 관계라 한 과제로 합침
    s = slide("과제 2: 공통 플랫폼 기반 Recipe Setup 지식 자산화",
              "엔지니어의 Setup 노하우를 **Workflow DB**로 축적, **하이브리드 공통 플랫폼**에서 실행")
    two_panels(s, [
        ("선정 배경", [
            "MI 엔지니어 순환 TF 파견 정책(고년차 위주)으로 __Recipe Setup 노하우 유지 어려움__",
            "장비군마다 화면 조작, 모델 운영, Workflow 작성을 개별로 풀어 __중복__",
            "지식 자산화가 선행되어야 __AI Agent가 Recipe 생성 가능__, 단일 기술로는 구현 어려움 (2026 Lesson Learned)"]),
        ("과제 목표 (정량)", [
            "1차 장비군 셋업 Workflow <확인: N>건 __지식 DB 등록__, 단위 작업 Agent 수행 성공 <X>%",
            "2027-06 공통 플랫폼 베타 (1차 장비군 엔지니어 PC), 2027-12 2차 장비군 <확인: N>개 합류"]),
        ("과제 목표 (정성)", [
            "셋업 절차를 __회사 지식 자산__으로 확보, 장비군 공통 ARC 개발 환경"])],
        [
        ("추진 방향", [
            "엔지니어 작업 녹화 → 절차, 노하우 추출 → 엔지니어 라벨링, 승인 → __Workflow DB 등록__",
            "생성형 AI(판단)와 Rule, CV, ML/DL(정밀 좌표, 검증)을 결합한 __하이브리드 실행 엔진__, 엔지니어 PC 설치형, 엔지니어 승인과 즉시 중단"]),
        ("기대효과", [
            "**정량**: 새 장비군 적용 시 __장비별 코드 개발 0건__. 시간 효과는 2028 보조 단계부터 측정",
            "**정성**: 저년차도 고년차의 __셋업 노하우 활용__, 장비군 중복 개발 제거"]),
        ("추진 기간", [
            "녹화와 베타 2027-01 ~ 06, 지식화와 2차 합류 2027-07 ~ 12"])], size=13)


def s_task3():
    # 2026 과제 4 "MI ARC 진척 점검과 진척률 관리"를 2027에도 유지 (2026-12-08 사용자: 유지할 2026 과제는 써도 됨)
    s = slide("과제 3: MI ARC 진척 점검과 진척률 관리",
              "2026 과제를 유지하되 **기준선 측정**으로 진척을 수치로 관리")
    two_panels(s, [
        ("선정 배경", [
            "2026 진척률 관리 목표 대비 __자동화 비율 기준선 미측정__, 진척을 수치로 확인할 수 없음",
            "BP사 합류는 장비군별 선택이고 합류 시 __개발 속도 저하__, 장비군별 진행 방식에 맞춘 점검 필요"]),
        ("과제 목표 (정량)", [
            "자동화 비율 기준선 측정: 1차 2027-02, 2차 2027-08",
            "2028~2029 목표 수치 2027-07 확정, 종합 과제 진척률 __40% @2027-12__"]),
        ("과제 목표 (정성)", [
            "장비군 공통 __진척 관리 기준__ 확립"])],
        [
        ("추진 방향", [
            "장비군별 기준선 측정 후 목표 확정, __반기 점검__ (2027-06, 12)",
            "공통 플랫폼 실행 로그로 자동화 비율 집계",
            "BP사 합류 장비군은 BP사와 __적용 대상 Model 선정__ 후 TRA*로 ARC 업무 Sequence별 진척 관리"]),
        ("기대효과", [
            "**정량**: 자동화 비율 월간 집계 (2028부터 자동)",
            "**정성**: 장비군별 추진 상황의 __객관적 비교__, 2028~2029 목표의 근거 확보"]),
        ("추진 기간", [
            "기준선 측정 2027-01 ~ 08, 반기 점검 2027-06, 12"])], h=COL_H - Inches(0.3))
    text(s, M, B.SRC_BOTTOM - Inches(0.2), W - 2 * M, Inches(0.2),
         "* TRA (Tech Roadmap Alignment): 자사와 BP사 간 기술 로드맵 조율", size=10, color=SUB, align=B.PP_ALIGN.RIGHT)


B.DECKS["kpi"] = ("arc-tf-kpi.pptx", [s_cover, s_review, s_summary, s_plan, s_direction, s_kpi, s_progress, s_task1, s_task2, s_task3])

if __name__ == "__main__":
    B.build("kpi")
