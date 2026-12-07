# korean-rag-bench

**한국어 문서 RAG에서 멀티모달(페이지 이미지) 표현이 텍스트 대비 언제, 얼마나 도움이 되는지** 측정하는 벤치마크.
[allganize/RAG-Evaluation-Dataset-KO](https://huggingface.co/datasets/allganize/RAG-Evaluation-Dataset-KO)
(5개 도메인 300문항)를 정답으로 쓰고, 검색 → 생성 → 채점까지 E2E로 평가한다.

- 문서 표현 3가지: PDF 텍스트 레이어 / VLM 페이지 전사 / 페이지 이미지
- 검색: Kiwi BM25, 텍스트 임베딩, 멀티모달 임베딩(Qwen3-VL-Embedding), 융합
- 생성: 로컬 Qwen3.8-27B (MLX). 같은 페이지를 텍스트로 줄지 이미지로 줄지만 바꿔 비교
- 채점: Claude(LLM-as-judge), allganize의 O/X 라벨로 사전 검증 (일치율 0.90, κ 0.80)
- 모든 결과를 근거 유형(문단 / 표 / 이미지)별로 분해

## 주요 결과 (PDF를 확보한 265문항)
**검색** (정답 페이지 Hit@1)
| 검색기 | 문서 표현 | 전체 | 문단 | 표 | 이미지 |
|---|---|---|---|---|---|
| BM25 띄어쓰기 | PDF 텍스트 | 0.481 | 0.595 | 0.422 | 0.196 |
| BM25 Kiwi 형태소 | PDF 텍스트 | 0.648 | 0.761 | 0.600 | 0.357 |
| Qwen3-Embedding-8B | PDF 텍스트 | 0.572 | 0.656 | 0.556 | 0.339 |
| Qwen3-VL-Embedding-8B | 페이지 이미지 | 0.625 | 0.644 | 0.489 | 0.679 |
| BM25 Kiwi | VLM 전사 | 0.746 | 0.798 | 0.578 | 0.732 |
| BM25 Kiwi + VL-8B 이미지 (점수 융합) | PDF 텍스트 + 이미지 | 0.731 | 0.767 | **0.711** | 0.643 |
| BM25 Kiwi + VL-8B 이미지 (점수 융합) | VLM 전사 + 이미지 | **0.780** | **0.804** | **0.711** | **0.768** |

**E2E 정답률** (검색 → 로컬 Qwen3.8-27B 생성 → Claude 채점. 리더보드 시스템 답변도 같은 채점기로 재채점)
| 시스템 | 생성 컨텍스트 | 전체 | 문단 | 표 | 이미지 |
|---|---|---|---|---|---|
| 이 프로젝트 | top-5 VLM 전사 | **0.815** | **0.878** | 0.778 | 0.661 |
| 이 프로젝트 | top-3 페이지 이미지 + PDF 텍스트 | 0.792 | 0.817 | **0.822** | **0.696** |
| Alli + Claude 3.5 Sonnet (리더보드 1위) | – | 0.785 | 0.872 | 0.667 | 0.625 |
| 이 프로젝트 | top-5 PDF 텍스트 | 0.740 | 0.823 | **0.822** | 0.429 |
| Alli + GPT-4o | – | 0.728 | 0.823 | 0.556 | 0.589 |
| 이 프로젝트 | top-3 페이지 이미지 | 0.694 | 0.677 | 0.778 | 0.679 |
| LangChain + GPT-4-turbo | – | 0.521 | 0.591 | 0.533 | 0.304 |

- **그림이 근거인 질문은 텍스트 레이어로 안 풀린다.** 텍스트 레이어가 없는 정답 페이지 22개는 텍스트 검색으로 한 건도 못 찾고,
  정답 페이지를 PDF 텍스트로 줘도 그림 질문 정답률이 0.375에 그친다 (이미지로 주면 0.625).
- **이미지만 주면 글이 빽빽한 페이지에서 손해다.** VLM이 숫자·글자를 잘못 읽는다(예: "1.44경원" → "1.44조원").
  텍스트를 같이 주면 이 오답 31개 중 28개가 정답이 된다.
- **VLM 전사(페이지 이미지 → 마크다운, 오프라인 1회)가 가장 효과적이다.** 같은 검색기·생성기에서 PDF 텍스트를
  VLM 전사로 바꾸면 0.740 → 0.815 (+7.5%p, McNemar p=0.005). 검색 단계에서도 BM25 그림 질문이 0.357 → 0.732.
- **검색 Hit@1을 0.731 → 0.780으로 올려도 E2E는 같다** (top-5 안에 정답이 들어오는 비율이 0.925 vs 0.928).
  이 데이터에서 병목은 검색보다 컨텍스트 표현이다.
- RRF 하이브리드는 이미지 검색의 이득을 지운다(그림 질문 0.679 → 0.357). 점수 기반 융합이 낫다.
- 리더보드 1위와의 차이(+3.0%p)는 통계적으로 유의하지 않다(p=0.40). 리더보드는 2024년 모델이라 참고용이다.
  이 실험의 주장은 생성기를 고정하고 컨텍스트 표현만 바꾼 내부 비교에 근거한다.

## 요구 사항
- Python 3.12, [uv](https://docs.astral.sh/uv/)
- Apple Silicon 기준으로 개발·측정했다 (M5 Max 64GB, 임베딩은 MPS). CUDA에서는 `retrieve.py`의 `device`만 바꾸면 된다.
- 생성: OpenAI 호환 `/v1/chat/completions` 서버 + 이미지 입력이 되는 VLM.
  기본값은 로컬 mlx-vlm 서버의 `models/Qwen3.8-27B-4bit`이다.
- 채점: Anthropic API 키 (`ANTHROPIC_API_KEY` 또는 `~/.config/anthropic/api_key`)
- 디스크: 임베딩 모델 약 40GB(HF 캐시), PDF·페이지 이미지·인덱스 약 1GB

## 설치
```bash
uv sync
./scripts/download_models.sh        # bge-m3, Qwen3-Embedding-8B, Qwen3-VL-Embedding-8B (이어받기 가능)
```

생성용 서버 설정은 환경변수로 바꾼다.
| 변수 | 기본값 |
|---|---|
| `KRB_LOCAL_BASE_URL` | `http://127.0.0.1:8080/v1` |
| `KRB_LOCAL_KEY_FILE` | `~/.config/llm-serving/api_key` |
| `KRB_LOCAL_MODEL` | `models/Qwen3.8-27B-4bit` |
| `KRB_JUDGE_MODEL` | `claude-opus-5-5` |
| `KRB_DATA`, `KRB_RESULTS` | `data/`, `results/` (실험용 샌드박스로 돌릴 때) |

## 실행
### 1. 데이터 준비
```bash
# HF 데이터셋 (질문·정답·리더보드 답변) -> data/raw/
uv run hf download allganize/RAG-Evaluation-Dataset-KO documents.csv rag_evaluation_result.csv \
  --repo-type dataset --local-dir data/raw
uv run python -m krb.prepare        # -> data/documents.csv, data/questions.csv (doc_id, 페이지 보정)
uv run python -m krb.collect        # 원본 PDF 수집 -> data/pdf/, 검증 결과 data/manifest.csv
```
HF 데이터셋에는 PDF가 없다. `krb.collect`가 allganize가 지정한 출처(정부·기관 게시판, Wayback)에서 받아
페이지 수로 판본을 검증한다. 현재 65개 중 58개를 확보했다.
못 받은 문서는 브라우저로 받아 `data/manual/`에 넣고 다시 실행하면 추가된다.

### 2. 검색 실험
```bash
./scripts/run_vlm_parse.sh          # (선택) 페이지 렌더링 + VLM 전사, 1,279페이지에 수 시간. 이어하기 가능
./scripts/run_retrieval.sh          # 렌더링·텍스트 추출·청킹 -> 검색기 전체 -> 평가
VLM=1 ./scripts/run_retrieval.sh    # VLM 전사 텍스트 검색까지 포함
```
임베딩은 `data/index/`에 캐시되므로 다시 돌리면 질의만 인코딩한다.

### 3. 생성 + 채점
```bash
uv run python -m krb.judge calibrate --n 400   # (선택) 채점기 검증, 약 $2.6
./scripts/run_generation.sh                    # oracle / 검색 결과로 생성 -> 생성 직후 채점
VLM=1 ./scripts/run_generation.sh              # VLM 전사 텍스트 컨텍스트 포함
```
생성은 설정당 약 25분(265문항)이고, 채점은 설정당 약 $1.5다. 생성과 채점 모두 중단 후 다시 실행하면 이어서 진행한다.

### 개별 명령
```bash
R() { uv run python -m krb.retrieve "$@"; }
R bm25  --chunks pymupdf__page --tokenizer kiwi
R dense --chunks pymupdf__page --model qwen3-vl-emb-8b --doc-input image   # text | image | text+image
R fuse  --method minmax --runs <runA> <runB> --weights 1 2                # rrf | minmax

uv run python -m krb.evaluate --runs <run...> [--by context_type|domain]
uv run python -m krb.generate --run <run> --context image --k 3           # 또는 --oracle
uv run python -m krb.judge grade --answers <answers 파일 이름>
uv run python -m krb.judge summary
```
run 이름 규칙: `{검색기}-{문서입력}__{파서}__{청킹}`. 예: `qwen3-vl-emb-8b-image__pymupdf__page`

## 구조
```
src/krb/
  prepare.py   HF CSV 정규화, doc_id 부여, 페이지 보정(PAGE_FIXES)
  collect.py   PDF 수집 (사이트별 resolver, Wayback fallback, 페이지 수 검증)
  parse.py     PDF -> 페이지 이미지 / PyMuPDF 텍스트 / VLM 전사
  chunk.py     페이지 단위 또는 재귀 분할 청크 (청크는 페이지를 넘지 않음)
  retrieve.py  BM25(Kiwi), dense(sentence-transformers), 융합(RRF / min-max)
  evaluate.py  파일·페이지 단위 Hit@k, MRR@10, nDCG@10
  generate.py  로컬 VLM으로 답변 생성 (컨텍스트: text / image / text+image)
  judge.py     Claude 채점 (1~5점, 4점 이상 O), 채점기 검증
scripts/       실험 전체를 돌리는 셸 스크립트
data/          데이터 (raw 외에는 git 제외)
results/       runs/ answers/ judged/ per_question/ + 요약 CSV
```

## 라이선스와 데이터
- 데이터셋: allganize/RAG-Evaluation-Dataset-KO (MIT).
- 원본 PDF와 파생물(페이지 이미지, 파싱 결과, 인덱스)은 각 기관의 저작물이라 저장소에 넣지 않는다. `krb.collect`로 직접 받는다.
