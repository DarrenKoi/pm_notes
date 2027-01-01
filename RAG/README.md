---
title: RAG 학습 노트
tags: [rag, index]
document_type: index
last_updated: 2027-01-01
category_major: "RAG"
category_middle: "안내"
category_minor: "전체 목차"
note_kind: "목차"
classified_on: "2027-01-01"
---

# RAG 학습 노트

> 문서에서 내용을 뽑아 검색하고, 그 근거로 답을 만들고, 결과를 평가하기까지 RAG 전 과정을 단계별로 정리한다.

RAG는 외부 근거를 검색해 모델 입력에 넣는 방식이다. 검색 결과가 있다고 정답이 보장되지는 않으므로 추출, 청킹, 검색, 생성을 나누어 설계하고 단계마다 따로 측정한다.

```
문서 추출과 청킹 → 검색 저장소 → 기본 RAG → 판별과 재검색 → 멀티에이전트
  chunking/        milvus/         advanced-rag/
                   opensearch/
       그래프와 도구 호출: langgraph/    대화 기억: memory/    평가: evaluation/
```

## 상황별로 먼저 볼 문서

| 하려는 일 | 문서 |
|---|---|
| RAG를 처음 만들어 본다 | [LangChain과 LangGraph 기초](./langgraph/langgraph-basics.md) → [Advanced RAG 파이프라인](./advanced-rag/advanced-rag-pipeline.md) |
| 엉뚱한 문서가 검색된다 | [OpenSearch 하이브리드 검색](./opensearch/hybrid-search.md), [Agentic RAG 구현](./advanced-rag/agentic-rag-implementation.md) |
| PDF, PPT, Excel이 잘 안 뽑힌다 | [문서 추출과 청킹 목차](./chunking/README.md) |
| DRM 때문에 파일을 열 수 없다 | [DRM 환경 목차](./chunking/drm/README.md) |
| 저장소를 고른다 | [Milvus 기초](./milvus/milvus-basics.md), [OpenSearch 기초](./opensearch/opensearch-basics.md) |
| 이전 대화를 기억하게 한다 | [대화 메모리](./memory/llm-conversation-memory.md) |
| 좋아졌는지 확인한다 | [벤치마크 읽기](./evaluation/benchmark-reading.md) |

## 1. LangChain과 LangGraph ([목차](./langgraph/README.md))

| 문서 | 내용 |
|---|---|
| [LangChain과 LangGraph 기초](./langgraph/langgraph-basics.md) | 역할 차이, 설치, 최소 chain, State, Node, Edge |
| [RAG와 Tool Calling 실전](./langgraph/rag-tool-calling-playbook.md) | 라우터와 도구 호출 루프 |
| [LangGraph 고급 패턴](./langgraph/langgraph-advanced.md) | 사람 승인, 서브그래프, 상태 저장, 스트리밍 |

## 2. 문서 추출과 청킹 ([목차](./chunking/README.md))

| 문서 | 내용 |
|---|---|
| [청킹 방법론 총론](./chunking/overview-chunking-methods.md) | 고정 크기, 재귀, 의미, 구조, 에이전트, Late Chunking 비교 |
| [PDF](./chunking/pdf-tokenization.md), [PowerPoint](./chunking/pptx-tokenization.md), [Excel](./chunking/xlsx-tokenization.md), [Word](./chunking/docx-tokenization.md) | 형식별 추출 방법과 출처 보존 |
| [2026년 사내 RAG 전략 메모](./chunking/recent-rag-strategy-2026.md) | 2026-03-14 당시 제안과 이후 검토 결과 |
| [DRM 환경 목차](./chunking/drm/README.md) | [스크린샷과 VLM 추출](./chunking/drm/screenshot-vlm-pipeline.md), [VLM 결과 청킹](./chunking/drm/vlm-chunking-strategy.md), [DRM 해제 후 하이브리드](./chunking/drm/post-drm-hybrid.md) |

## 3. 검색 저장소

두 저장소를 모두 쓸 필요는 없다. 키워드 검색과 벡터 검색을 한 엔진에서 하려면 OpenSearch, 벡터 검색만 따로 두려면 Milvus부터 본다.

**Milvus** ([목차](./milvus/README.md))

| 문서 | 내용 |
|---|---|
| [Milvus 기초](./milvus/milvus-basics.md) | 아키텍처, Collection, 인덱스, 유사도 검색 |
| [Milvus RAG 연동](./milvus/milvus-rag-integration.md) | LangChain 래퍼, PDF 적재, retriever, 기본 RAG 체인 |

**OpenSearch** ([목차](./opensearch/README.md))

| 문서 | 내용 |
|---|---|
| [OpenSearch 기초](./opensearch/opensearch-basics.md) | 아키텍처, 설치, 인덱스와 문서 CRUD |
| [키워드 검색 (BM25)](./opensearch/keyword-search-bm25.md) | 쿼리 종류, 분석기, 한국어 처리 |
| [벡터 검색 (k-NN)](./opensearch/vector-search-knn.md) | 임베딩 인덱싱, 필터, 유사도 검색 |
| [하이브리드 검색](./opensearch/hybrid-search.md) | 점수 정규화, RRF, 재정렬 |
| [RAG 파이프라인 연동](./opensearch/rag-integration.md) | LangChain retriever, hybrid retriever |
| [Python 클라이언트](./opensearch/python-client.md) | 대량 색인, 전체 조회, 비동기, 오류 처리 |
| [성능 최적화](./opensearch/performance-optimization.md) | 샤드, 메모리, 색인과 검색 튜닝 |
| [Settings 실무 가이드](./opensearch/settings/README.md) | 매핑, 템플릿, alias, rollover, 보존 정책 |
| [opensearch_handler](./opensearch/opensearch-handler.md) | 범용 Python 래퍼 사용법 |

## 4. 고급 RAG ([목차](./advanced-rag/README.md))

| 문서 | 내용 |
|---|---|
| [Advanced RAG 파이프라인](./advanced-rag/advanced-rag-pipeline.md) | 적재, 분할, 임베딩, Chroma, retriever |
| [Agentic RAG 구현](./advanced-rag/agentic-rag-implementation.md) | 관련성 판별과 재검색(Corrective RAG), 답변 근거 검증, 웹 검색 폴백 |
| [RAG 확장 기법](./advanced-rag/rag-extensions.md) | HyDE, 대화 이력, Naive RAG와 비교한 기록 |
| [멀티에이전트 RAG 통합](./advanced-rag/multi-agent-rag-integration.md) | supervisor, SKILL.md 기반 SubAgent, 도구 정의 |

## 5. 대화 메모리

| 문서 | 내용 |
|---|---|
| [LLM 대화 메모리 시스템](./memory/llm-conversation-memory.md) | 단기, 중기, 장기 기억의 구분과 요약, 사실 추출 |
| [OpenSearch 대화 메모리 구현](./memory/conversation-memory-opensearch.md) | 위 개념을 OpenSearch 인덱스 3개로 구현 |

## 6. 평가

| 문서 | 내용 |
|---|---|
| [벤치마크를 읽고 적용하는 방법](./evaluation/benchmark-reading.md) | MRR, Hit@K, judge 점수의 뜻과 재현 조건 |
| [BAEUM.AI RAG Bench 관찰 기록](./evaluation/rag_baeum_site_analysis.md) | 2026-07-09 화면 기록. 현재 순위와 가격은 미확인 |

## 휴대폰, 태블릿에서 읽기

이 폴더의 문서 전체를 한 페이지로 묶은 HTML이 claude.ai에 있다: <https://claude.ai/artifact/HxRpLhJdwQqLNPcTTFtdc2>

- 비공개 링크다. 본인 claude.ai 계정으로 로그인해야 열린다.
- `.md`를 고쳐도 자동으로 반영되지 않는다. 저장소 루트에서 `python scripts/build_folder_html.py RAG`로 `reading.html`을 다시 만든 뒤, Claude Code에 같은 링크로 다시 게시해 달라고 요청한다.

## 읽을 때 주의할 점

- 예제는 로컬 fixture나 모의 서버로 확인한 학습용 코드다. 실제 사내 서버, 모델 품질, 운영 부하는 확인하지 않았다.
- 같은 주제는 대표 문서 하나에서만 설명한다. 재검색 그래프는 `agentic-rag-implementation.md`, OpenSearch 튜닝은 `performance-optimization.md`, 청킹 방법은 `overview-chunking-methods.md`가 대표다.
- 출처, 설치 판본, 문서별 검증 범위는 `organization-log.md`에 있다.
