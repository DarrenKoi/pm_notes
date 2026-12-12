---
tags: [semiconductor, vision, classifier, synthetic-data, vlm]
level: intermediate
last_updated: 2026-12-13
---

# SEM 이미지 두 장으로 정합 상태를 판정하는 작은 분류기

같은 패턴의 기준 영상과 위치 보정 후 영상을 나란히 본다고 하자. 두 영상에서 같은 모서리가 같은 자리에 놓였는지가 질문이다. 먼저 상관 기반 정합으로 잔여 이동량을 구해 허용오차와 비교한다. 반복 패턴이나 낮은 대비 때문에 이 방법이 자주 틀리는 사건을 모으면 학습 모델이 필요한지 판단할 수 있다.

## 1. 무엇을 만들어 무엇을 학습하는가

| 용어 | 이 예제의 역할 | 학습할 때 달라지는 것 |
|---|---|---|
| 전용 모델 | 정합 통과 또는 검토라는 한 과제에 맞춘 전체 모델 | 이 예에서는 인코더와 분류기를 묶어 배포한다. 다른 전용 모델은 좌표나 마스크를 출력할 수도 있다 |
| 비전 인코더 | 픽셀 배열을 비교 가능한 숫자 배열인 특징으로 바꾼다. 같은 인코더에 기준 영상과 검사 영상을 차례로 넣는다 | 기존 학습 가중치를 고정하면 두 영상에 같은 변환이 적용된다. 새 영상마다 출력 특징은 달라진다 |
| 분류기 또는 분류 헤드 | 두 특징의 차이를 받아 클래스별 점수를 계산한다 | 특징마다 얼마의 가중치를 줄지와 클래스별 기본 점수인 편향을 학습한다 |
| 어댑터 | 이미 학습된 모델 안에 과제별로 추가하는 학습 가능한 부분 | 예컨대 LoRA는 기존 선형층 W를 고정하고 두 작은 행렬 A와 B를 학습해 출력에 s·B(Ax)를 더한다. s는 배율이다 |
| VLM | 영상을 보고 지시에 맞춰 판정과 근거를 문장으로 생성한다 | 필요한 경우 언어부 등에 LoRA를 붙여 답변 형식을 학습한다. 어떤 층을 갱신했는지 기록한다 |

'전용'은 용도, '분류기'는 출력 기능, '어댑터'는 모델을 조정하는 수단을 가리킨다. 한 전용 분류기에 어댑터가 들어갈 수도 있다. 아래에서는 마지막 분류기만 학습한다. [PyTorch 전이 학습 예제](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)와 [LoRA 논문](https://arxiv.org/abs/2106.09685)을 참고한다.

## 2. 합성 데이터 한 건의 구조

[정합 쌍을 만드는 특허 사례](https://patents.google.com/patent/US11022566B1/en)를 참고해 단순화한 설계다. 아래 그림과 숫자는 설명용이다. 두 영상의 시야, 픽셀 크기, 방향과 원점을 먼저 맞춘다. 실무에서는 엔지니어가 정합을 확인한 넓은 원본에서 같은 크기의 창을 두 번 잘라낸다.

```text
기준 ref           통과 ok           검토 shifted
..##......         ..##......        ....##....
..##......         ..##......        ....##....
..######..         ..######..        ....######
..........         ..........        ..........
같은 모서리         잔차 0             모서리가 오른쪽으로 이동
```

원본에서 왼쪽으로 8 px 옮긴 창을 자르면 같은 패턴이 창 안에서 오른쪽으로 8 px 이동한다. 아래 예제는 가로 잔차의 절댓값이 2 px 이하면 통과로 정한다. 실제 기준은 공정 허용오차와 픽셀 보정값에서 정한다. 예를 들어 2 nm/px라면 8 px는 16 nm다. 원래 정합 오차가 알려져 있으면 합성 이동을 더한 **최종 잔차**로 라벨을 다시 계산한다.

파일은 따로 두고 JSONL 한 줄에 한 쌍을 기록한다. 같은 원본에서 파생된 두 줄은 같은 그룹이다.

```jsonl
{"id":"e17-a","group":"wafer07-site17","split":"train","images":["ref.png","ok.png"],"label":0,"audit":{"synthetic":true,"dx_px":0,"dy_px":0}}
{"id":"e17-b","group":"wafer07-site17","split":"train","images":["ref.png","shifted.png"],"label":1,"audit":{"synthetic":true,"dx_px":8,"dy_px":0}}
```

- **입력**은 images 순서대로 읽은 두 장의 픽셀이다. 경로 문자열, 합성 여부, 변환량과 정답은 모델에 넣지 않는다. 이동량 자체가 입력이면 답이 노출된다.
- **정답**은 0(통과), 1(검토)이다. 합성 이동으로 대전이나 장비 고장을 정답으로 붙일 수는 없다.
- **관리 정보**는 분할과 추적에 쓴다. 원본 웨이퍼와 재시도 묶음을 먼저 나눈 뒤 학습 묶음에서만 합성한다. 새 패턴 일반화가 목표라면 같은 템플릿 계열도 함께 격리한다.

## 3. 실행 예제

Python 3.12와 PyTorch, torchvision, Pillow를 사용한다. 첫 실행에는 [ResNet-18 가중치](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)가 필요하다. 폐쇄망에서는 승인된 파일을 미리 준비한다. 아래 코드는 메모리에서 가상 패턴을 만들고 위 두 줄과 같은 영상 쌍으로 한 번 학습한다. 실제 SEM 파일을 읽을 때는 사전에 정한 명암 변환을 양쪽에 동일하게 적용한다.

```python
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.transforms.functional import normalize

torch.manual_seed(7)
# 기준 창보다 넓게 그려서 이동 뒤에도 검은 패딩이 생기지 않게 한다.
field = torch.full((1, 224, 256), 0.2)
field[:, 48:168, 80:96] = 0.8
field[:, 152:168, 80:176] = 0.8
ref = field[:, :, 16:240]
ok = field[:, :, 16:240]
shifted = field[:, :, 8:232]
images = torch.stack([ref, ok, ref, shifted]).repeat(1, 3, 1, 1)
x = normalize(images, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
y = torch.tensor([0, 1])

encoder = resnet18(weights=ResNet18_Weights.DEFAULT)
width = encoder.fc.in_features
encoder.fc = nn.Identity()
encoder.requires_grad_(False).eval()
with torch.no_grad():
    z = encoder(x).reshape(2, 2, width)
    diff = (z[:, 0] - z[:, 1]).abs()

head = nn.Linear(width, 2)
optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
before = head.weight.detach().clone()
optimizer.zero_grad()
loss = nn.functional.cross_entropy(head(diff), y)
loss.backward()
optimizer.step()
assert diff.shape == (2, 512) and diff[0].max() == 0 and diff[1].max() > 0
assert torch.isfinite(loss) and not torch.equal(before, head.weight)
assert all(p.grad is None for p in encoder.parameters())
```

4장의 회색조 영상을 3채널로 복제해 넣는다. 인코더의 기존 분류층을 제거하면 영상마다 512개 숫자가 나온다. 두 장씩 묶어 원소별 절대 차이를 구하면 두 사건에 대해 512개씩 남는다. 분류기는 각 사건에서 점수 두 개를 출력한다. 학습 파라미터는 가중치 512 × 2와 편향 2를 합쳐 **1,026개**다. 인코더 추론 비용은 별도로 든다.

교차 엔트로피는 정답 클래스에 낮은 확률을 준 경우 손실을 키운다. 학습 때는 정규화 전 점수를 손실 함수에 전달한다. 추론 때는 `head(diff).softmax(dim=1)[:, 1]`로 검토 점수를 얻는다. 임계값은 실제 검증셋에서 정한다.

이 예제에서는 통과 쌍이 완전히 같아 픽셀 차이만으로도 풀린다. 실제로는 **잘 맞은 서로 다른 촬영본**도 통과에 넣고 양쪽 클래스에 같은 범위의 잡음·명암 변화를 준다. 경계 안팎의 작은 잔차와 반복 패턴도 포함한다. 전역 평균 특징은 미세 이동에 둔감할 수 있고 절대 차이는 이동 방향을 잃는다. 방향이나 보정량이 필요하면 공간 특징 맵의 상관 피크와 좌표를 보존한다.

## 4. 같은 쌍으로 설명을 학습하면

아래는 두 번째 사건을 다중 영상 VLM용으로 바꾼 한 레코드다. [멀티모달 메시지 형식](https://huggingface.co/docs/transformers/chat_templating_multimodal)에 맞춰 로더가 path를 실제 영상으로 읽는다. 두 장을 지원하는 모델의 processor로 영상과 텍스트를 함께 변환한다.

```json
{
  "messages": [
    {"role":"user","content":[
      {"type":"text","text":"첫째는 기준, 둘째는 정합 후 영상이다. 통과 또는 검토를 고르고 보이는 근거만 한 문장으로 써라."},
      {"type":"image","path":"ref.png"},
      {"type":"image","path":"shifted.png"}
    ]},
    {"role":"assistant","content":[
      {"type":"text","text":"검토. 두 번째 영상에서 L자 모서리가 기준보다 오른쪽에 있다."}
    ]}
  ]
}
```

학습 배치에는 텍스트 토큰, 영상 텐서, 주의 마스크와 정답 토큰을 담는다. 모델별 템플릿을 적용한 뒤 사용자 질문, 영상 자리, 패딩은 손실에서 제외하고 답변에만 손실을 준다. 추론할 때는 마지막 assistant 정답을 뺀다. 프롬프트에 없는 정확한 이동량이나 물리적 원인을 생성하게 하지 않는다.

## 5. 실제 데이터에서 무엇을 비교할까

| 실험 | 입력 | 확인할 내용 |
|---|---|---|
| 기존 규칙 | 매칭 점수, 후보 수, 좌표 잔차 | 반복 패턴에서 높은 점수로 잘못 통과한 건수 |
| 영상만 | 기준·검사 영상 특징 차이 | 규칙이 놓친 건 중 새로 찾은 수와 새로 생긴 오경보 |
| 영상과 로그 | 512개 특징에 학습셋 기준으로 표준화한 점수와 X/Y 잔차 추가 | 515개 입력의 선형층이 같은 검토량에서 오통과를 더 줄이는지 |
| 합성 효과 | 실제 학습 건만 사용한 경우와 합성을 추가한 경우 | 같은 실제 시험셋에서 장비·패턴별 미검출 변화 |

판정 기준은 기존 장비 코드와 독립적으로 검토한 실제 정합 여부다. 예를 들어 실제 불량 40건 중 2건을 통과시키면 미검출률은 5%다. 전체 1,000건 중 80건을 검토로 보내면 검토율은 8%다. 두 비율을 함께 본다. 로그 누락이나 미등록 배율은 검토 대상으로 분리한다. 이 단계의 출력은 검토 순서에만 쓰고 [레시피 보정](./12-cd-sem-patents.md)은 별도로 검증한다.
