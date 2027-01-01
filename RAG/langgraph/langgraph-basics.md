---
tags: [langchain, langgraph, state-graph, workflow]
level: beginner
last_updated: 2027-01-01
reviewed_on: 2026-10-04
review_status: partial
document_type: learning
category_major: "RAG"
category_middle: "LangChain과 LangGraph"
category_minor: "기초"
note_kind: "학습"
classified_on: "2027-01-01"
---

# LangChain과 LangGraph 기초

> [!info] 검토 — 2026-10-04
> 공식 근거·설치 판본·실행 검증은 [RAG 정리 기록](../organization-log.md)에 있다. 실제 모델 품질·사내 권한·운영 서비스는 미확인이다. 입력과 객체를 명시적으로 전달하는 학습 함수이며 자동 모델 호출은 하지 않는다.


> LangChain으로 구성 요소를 만들고, LangGraph로 그 실행 순서를 상태 기반 그래프(Stateful Graph)로 제어한다.


## 왜 필요한가? (Why)

### LangChain만으로는 부족한 경우

LangChain의 LCEL(LangChain Expression Language)은 구성 요소 조립을 지원하며 분기/병렬도 표현할 수 있다. 하지만 실무에서는 더 복잡한 흐름이 필요하다:

- **조건 분기**: 사용자 질문 유형에 따라 다른 처리 경로
- **반복(Loop)**: 결과가 불충분하면 다시 검색/생성
- **병렬 처리**: 여러 작업을 동시에 수행 후 결과 합산
- **상태 관리**: 각 단계의 결과를 누적하며 다음 단계에 전달

LangGraph는 이런 **비선형 워크플로우**를 그래프 구조로 깔끔하게 표현한다.

### LangChain vs LangGraph 비교

LangChain은 **무엇을 실행할지**(프롬프트, 검색, 도구)를, LangGraph는 **어떤 순서와 조건으로 실행할지**(라우팅, 루프, 종료 조건)를 맡는다. 실무에서는 둘을 함께 쓴다.

| 특성 | LangChain (LCEL) | LangGraph |
|------|------------------|-----------|
| 흐름 구조 | chain·branch·parallel 조합 | 상태 기반 그래프/사이클 |
| 상태 관리 | 제한적 | 명시적 State 객체 |
| 조건 분기 | RunnableBranch | Conditional Edge |
| 반복/루프 | 호출자가 루프/수명을 설계 | 그래프 내 사이클·체크포인트 지원 |
| 적합한 경우 | 단순 파이프라인 | 복잡한 에이전트/RAG |

## 핵심 개념 (What)

### 1. State (상태)

그래프 노드가 읽고 갱신하는 데이터 구조. 이 예제는 TypedDict를 사용하며 런타임 검증은 별도다. 필수 입력 question과 노드가 채울 필드를 구분한다.

```python
from typing import TypedDict, Annotated, Required
from operator import add

class GraphState(TypedDict, total=False):
    question: Required[str]                # 사용자 질문
    documents: list[str]                   # 검색된 문서
    generation: str                        # 생성된 답변
    steps: Annotated[list[str], add]       # 실행 이력 (누적)
```

`Annotated[list[str], add]`는 새 리스트를 기존 리스트와 연결한다. 노드는 새 단계만 반환해야 하며 전체 이력을 다시 반환하면 중복된다. 일반 key는 기본적으로 덮어쓴다. 병렬 갱신·messages 삭제 등은 key별 reducer 계약을 설계한다.

### 2. Node (노드)

그래프의 각 처리 단계. 일반 Python 함수로 정의한다. State를 입력받고, 업데이트할 State를 반환한다.

```python
def retrieve(state: GraphState) -> dict:
    """문서 검색 노드"""
    question = state["question"]
    documents = retriever.invoke(question)  # 실제 retriever의 반환은 Document 목록
    return {"documents": [d.page_content for d in documents], "steps": ["retrieve"]}
```

### 3. Edge (엣지)

노드 간의 연결. 실행 순서를 정의한다.

- **일반 Edge**: A → B (항상 B로 이동)
- **Conditional Edge**: A → B 또는 C (조건에 따라 분기)

### 4. StateGraph

위 요소들을 조합해 그래프를 구성하는 클래스.

```python
from langgraph.graph import StateGraph, START, END

graph = StateGraph(GraphState)
```

### 5. 특수 노드

- `START`: 그래프의 시작점
- `END`: 그래프의 종료점

## 어떻게 사용하는가? (How)

### 설치

```bash
# 검증한 실습 판본. 최신 버전이나 운영용 lock이 아니다.
python -m pip install langchain==1.4.3 langgraph==1.2.12 langchain-openai==1.6.7
python -m pip install langchain-community==0.4.2 langchain-text-splitters==1.1.3 faiss-cpu==1.15.1
```

### LangChain 최소 예제 (Chain)

분기나 반복이 없으면 chain 하나로 충분하다. `prompt | llm | parser`처럼 LCEL로 구성 요소를 잇는다.

```python
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

def make_llm():
    # 호출할 때 객체를 만든다. invoke는 승인된 환경에서 실행한다.
    return ChatOpenAI(model=os.environ["LLM_MODEL"], temperature=0)

def build_chain(llm):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "너는 친절한 기술 튜터다."), ("human", "{question}")
    ])
    return prompt | llm | StrOutputParser()

def ask_chain(chain, question: str) -> str:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("비어 있지 않은 question 필요")
    answer = chain.invoke({"question": question})
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("텍스트 답변 없음")
    return answer

# chain = build_chain(make_llm())
# print(ask_chain(chain, "RAG가 뭔지 3줄로 설명해줘"))
```

temperature=0은 완전한 재현성을 보장하지 않는다. 모델 교체는 쉬워지지만 tool, JSON, vision 지원과 인증 방식은 provider마다 따로 확인한다.

### LangGraph 기본 예제: 질문 분류 → 응답 생성 그래프

```python
from typing import TypedDict, Required, Literal
from langgraph.graph import StateGraph, START, END

def response_text(response) -> str:
    if not isinstance(response.content, str) or not response.content.strip():
        raise ValueError("비어 있지 않은 텍스트 응답 필요")
    return response.content.strip()

class State(TypedDict, total=False):
    question: Required[str]
    category: Literal["technical", "general"]
    answer: str

def build_classifier(llm):
    def classify(state):
        question = state.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("질문 필요")
        category = response_text(llm.invoke(f"질문을 technical 또는 general 한 단어로 분류: {question}")).lower()
        if category not in {"technical", "general"}:
            raise ValueError("분류 미확인; general로 자동 변환하지 않음")
        return {"category": category}
    def answer_technical(state):
        return {"answer": response_text(llm.invoke(f"기술 전문가로서 상세히 답하세요: {state['question']}"))}
    def answer_general(state):
        return {"answer": response_text(llm.invoke(f"친절하게 간단히 답하세요: {state['question']}"))}
    graph = StateGraph(State)
    graph.add_node("classify", classify)
    graph.add_node("answer_technical", answer_technical)
    graph.add_node("answer_general", answer_general)
    graph.add_edge(START, "classify")
    graph.add_conditional_edges("classify", lambda s: s["category"],
                                {"technical": "answer_technical", "general": "answer_general"})
    graph.add_edge("answer_technical", END)
    graph.add_edge("answer_general", END)
    return graph.compile()

# app = build_classifier(승인된_llm_객체)
# result = app.invoke({"question": "FastAPI에서 의존성 주입은 어떻게 작동하나요?"})
```

### 그래프 시각화

```python
def graph_mermaid(app) -> str:
    # Mermaid 소스 텍스트만 생성하며 외부 이미지 API에 전송하지 않는다.
    return app.get_graph().draw_mermaid()

# print(graph_mermaid(app))  # 별도 renderer 사용은 실행 환경에서 확인
```

### 실행 흐름 요약

```
START
  ↓
classify (질문 분류)
  ↓ (conditional)
  ├─ "technical" → answer_technical → END
  └─ "general"  → answer_general  → END
```

## 핵심 정리

| 개념 | 역할 | Python 타입 |
|------|------|-------------|
| State | 그래프 공유 데이터 | `TypedDict` |
| Node | 처리 단계 | 함수 (`state → dict`) |
| Edge | 노드 간 연결 | `add_edge()` |
| Conditional Edge | 조건부 분기 | `add_conditional_edges()` |
| StateGraph | 그래프 빌더 | `StateGraph(State)` |

## 확장할 수 있는 기능

| 기능 | 내용 | 문서 |
|---|---|---|
| 도구 호출 | 모델이 도구를 고르고 결과를 본 뒤 답한다 | [RAG와 Tool Calling 실전](./rag-tool-calling-playbook.md) |
| 사람 승인, 상태 저장, 스트리밍 | 실행을 멈추고 재개하거나 진행 상황을 보낸다 | [LangGraph 고급 패턴](./langgraph-advanced.md) |
| 판별과 재검색 | 검색 결과가 나쁘면 검색어를 고쳐 다시 찾는다 | [Agentic RAG 구현](../advanced-rag/agentic-rag-implementation.md) |
| 멀티에이전트 | supervisor가 전문 에이전트에 일을 나눈다 | [멀티에이전트 RAG 통합](../advanced-rag/multi-agent-rag-integration.md) |
| 장기 메모리 | 사용자별 기억을 저장하고 검색한다 | [대화 메모리](../memory/llm-conversation-memory.md) |

## 설계 체크리스트

- 상태(state)에 무엇을 저장할지 먼저 정의했는가?
- 종료 조건(END)과 최대 반복 횟수를 정의했는가?
- 실패했을 때의 경로(재시도, 간단 답변, 보류)를 마련했는가?
- 도구 결과를 검증하고 권한 범위를 제한했는가?
- chunk, index, retriever 설정을 측정 결과로 조정하는가?

## 참고 자료 (References)

- [LangGraph 공식 문서](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangGraph GitHub](https://github.com/langchain-ai/langgraph)
- [LangGraph Conceptual Guide](https://docs.langchain.com/oss/python/langgraph/graph-api)

## 관련 문서

- [LangGraph 시리즈 목차](./README.md)
- [다음: RAG와 Tool Calling 실전](./rag-tool-calling-playbook.md)
