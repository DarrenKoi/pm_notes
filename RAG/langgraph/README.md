---
tags: [langchain, langgraph, rag, tool-calling, agent]
level: beginner → advanced
last_updated: 2027-01-01
reviewed_on: 2026-10-04
review_status: partial
document_type: index
category_major: "RAG"
category_middle: "LangChain과 LangGraph"
category_minor: "목차"
note_kind: "목차"
classified_on: "2027-01-01"
---

# LangChain과 LangGraph 시리즈

> LangChain으로 구성 요소를 만들고 LangGraph로 제어 흐름을 설계해 RAG와 Tool Calling 에이전트를 조립한다.

> [!info] 검토: 2026-10-04
> 공식 근거, 설치 판본, 실행 검증은 [RAG 정리 기록](../organization-log.md)에 있다. 실제 모델 품질, 사내 권한, 운영 서비스는 미확인이다. 예제 함수는 정의만으로 모델을 호출하지 않는다.

## 문서 목차

| 순서 | 문서 | 내용 | 난이도 |
|---|---|---|---|
| 1 | [LangChain과 LangGraph 기초](./langgraph-basics.md) | 역할 차이, 설치, 최소 chain, State, Node, Edge, 분류 그래프 | ⭐ |
| 2 | [RAG와 Tool Calling 실전](./rag-tool-calling-playbook.md) | 질문을 직접 답변, RAG, 도구로 보내는 라우터와 도구 호출 루프 | ⭐⭐ |
| 3 | [LangGraph 고급 패턴](./langgraph-advanced.md) | Human-in-the-loop, Subgraph, Persistence, Streaming | ⭐⭐⭐ |

관련성 판별과 재검색 루프(Corrective RAG)는 [Agentic RAG 구현](../advanced-rag/agentic-rag-implementation.md)에서 다룬다.

## 사전 준비

- Python 기본 문법, RAG 기본 개념(Retriever, Vector Store)
- 환경 변수: `LLM_MODEL`, `EMBEDDING_MODEL`, OpenAI를 쓸 때는 `OPENAI_API_KEY`. 사내 호환 gateway는 승인된 base_url과 api_key로 객체를 따로 만들고 기능별 지원을 확인한다.
- 설치 명령은 1번 문서에 있다. SQLite 예제에는 `langgraph-checkpoint-sqlite==3.1.1`이 더 필요하다.

Python 3.14.2 임시 환경에서 로컬 fixture로 확인했다. Python 3.11 이상 전체의 호환성은 확인하지 않았다. checkpointer, 프롬프트, 모델 판정은 인증된 승인이나 답변의 사실성을 보장하지 않는다.
