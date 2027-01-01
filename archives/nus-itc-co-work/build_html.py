"""report.md -> report.html (그림까지 넣은 단일 파일). 실행: python build_html.py  (markdown 패키지 필요)"""
import base64
import re
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
src = re.sub(r"\A---\n.*?\n---\n", "", (HERE / "report.md").read_text(encoding="utf-8"), flags=re.S)
body = markdown.markdown(src, extensions=["tables", "sane_lists"])


def embed(m):
	alt, path = m.group(1), HERE / m.group(2)
	if path.suffix == ".svg":
		return path.read_text(encoding="utf-8")
	return f'<img alt="{alt}" src="data:image/png;base64,{base64.b64encode(path.read_bytes()).decode()}">'


# 그림 + 바로 아래 이탤릭 설명 -> figure
body = re.sub(r"<p>(<img [^>]*>)</p>\s*<p><em>(.*?)</em></p>", r"<figure>\1<figcaption>\2</figcaption></figure>", body, flags=re.S)
body = re.sub(r'<img alt="([^"]*)" src="(figures/[^"]+)" ?/?>', embed, body)

# 본문 인용 [4, 5] -> 참고 자료 링크, 참고 자료 항목에 id 부여
main, refs = body.split("<h2>참고 자료</h2>")
n_refs = len(re.findall(r"<li>", refs))
cited = set()


def cite(m):
	nums = [int(x) for x in m.group(1).split(",")]
	assert max(nums) <= n_refs, f"없는 참고 자료 번호: {nums}"
	cited.update(nums)
	return '<span class="cite">[' + ", ".join(f'<a href="#ref{n}">{n}</a>' for n in nums) + "]</span>"


main = re.sub(r"\[(\d+(?:, \d+)*)\]", cite, main)
assert cited == set(range(1, n_refs + 1)), f"인용되지 않은 참고 자료: {set(range(1, n_refs + 1)) - cited}"
count = iter(range(1, n_refs + 1))
refs = re.sub(r"<li>", lambda m: f'<li id="ref{next(count)}">', refs)
body = main + '<section class="refs"><h2>참고 자료</h2>' + refs + "</section>"

body = body.replace("<table>", '<div class="tbl"><table>').replace("</table>", "</table></div>")
for label, cls in [("맞지 않음", "no"), ("가능성 높음", "yes"), ("사전 검토", "mid"), ("우선순위 낮음", "low")]:
	body = body.replace(f"<td><strong>{label}</strong></td>", f'<td><span class="pill {cls}">{label}</span></td>')

title = re.search(r"^# (.+)$", src, flags=re.M).group(1)
CSS = """
:root{color-scheme:light;--ink:#1b2127;--sub:#5a646e;--line:#dfe4e8;--accent:#1f5fae;--bg:#fff;--soft:#f4f7fa}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.7 "Apple SD Gothic Neo","Malgun Gothic","Noto Sans KR",sans-serif;word-break:keep-all;overflow-wrap:anywhere}
main{max-width:900px;margin:0 auto;padding:44px 22px 80px}
h1{font-size:30px;line-height:1.35;margin:0 0 20px}
h2{font-size:21px;margin:44px 0 12px;padding-top:18px;border-top:1px solid var(--line)}
p{margin:12px 0}ul,ol{padding-left:22px;margin:10px 0}li{margin:5px 0}
a{color:var(--accent)}
blockquote{margin:0 0 22px;padding:16px 20px;background:var(--soft);border-radius:8px;font-size:17px}blockquote p{margin:0}
.tbl{overflow-x:auto;margin:16px 0}table{border-collapse:collapse;width:100%;min-width:620px;font-size:14.5px;line-height:1.55}
th{text-align:left;border-bottom:2px solid var(--ink);padding:8px 10px;white-space:nowrap}td{border-bottom:1px solid var(--line);padding:9px 10px;vertical-align:top;overflow-wrap:normal}
td:first-child{min-width:64px}
.pill{display:inline-block;white-space:nowrap;padding:2px 10px;border-radius:999px;font-weight:700;font-size:13px}
.no{background:#fbe3e1;color:#8f1d14}.yes{background:#dcf1e3;color:#12572c}.mid{background:#fdeecb;color:#6b4700}.low{background:#e9ecef;color:#454d55}
figure{margin:22px 0;padding:14px;border:1px solid var(--line);border-radius:8px}figure img,figure svg{display:block;width:100%;height:auto}
figcaption{margin-top:10px;font-size:13.5px;line-height:1.6;color:var(--sub)}
.cite{font-size:.85em;white-space:nowrap}.cite a{text-decoration:none}
.refs{font-size:14px;color:var(--sub)}.refs li:target{background:#fff6d6}
@media(max-width:600px){h1{font-size:24px}figure{padding:8px;overflow-x:auto}figure svg{min-width:640px}}
@media print{main{max-width:none;padding:0}h2{break-after:avoid}figure,tr{break-inside:avoid}}
"""
(HERE / "report.html").write_text(
	f'<!DOCTYPE html>\n<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
	f"<title>{title}</title>"
	'<meta name="claude:search" content="NUS HEAT Lab의 열측정 연구와 창업 기업 히트메트릭엑스를 반도체 계측과 검사(MI) 관점에서 검토한 한 페이지 조사 보고서. MI 적용 분야별 가능성 표, 논문 주제 분포, 길이 비교 도표, 회사 개요, 협력 주제 제안, 반복 재현성과 장비 간 일치를 묻는 질문지, 참고 자료를 담은 흰 배경 문서.">'
	f"<style>{CSS}</style></head><body><main>{body}</main></body></html>\n",
	encoding="utf-8",
)
print("wrote report.html")
