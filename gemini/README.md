# OPC / Gemini 2.5 Flash — training-data disclosure note

This note records a **literature- and policy-grounded caution** relevant to using Gemini as a baseline on OPC (`opc_eval.csv`, etc.). It is **not** legal advice.

---

## 한글본 (Korean)

공개적으로 확인할 수 있는 근거만 놓고 보면, **Gemini 2.5 Flash가 OPC를 학습 데이터로 사용했다는 문서나 모델 카드 수준의 명시**는 찾기 어렵습니다.

Gemini 2.5 계열의 **프리트레이닝 데이터 컷오프가 2025-01로 공개**되어 있고, OPC의 **공개·대회적 관측이 2025년 중후반 이후에 두드러진다**면, 시간축만으로 볼 때 **학습 코퍼스에 OPC가 포함되었을 가능성은 낮아 보인다**는 **추론**을 할 수 있습니다.

다만 Google이 **개별 데이터셋의 포함 여부를 공개적으로 확정**해 주는 자료는 일반적으로 기대하기 어렵기 때문에, **“절대 포함되지 않았다”**처럼 **단정하는 표현은 피하는 것**이 안전합니다. 논문·리포트에서는 **불확실성을 한 문장으로 명시**하고, 본 실험을 **소규모 sanity-check / 정성·한계 확인** 프레이밍으로 두는 편이 무난합니다.

---

## English

Based on **publicly checkable** sources, it is **difficult to find** a model card or developer document that **explicitly states** that **Gemini 2.5 Flash** was trained on **OPC** (or any identically named polymer inverse-design benchmark corpus).

Gemini 2.5 family models publicly disclose a **pre-training data cutoff around January 2025**. If OPC’s **public release / competition visibility** is **strongly concentrated in mid–late 2025 or later**, then **on a timeline argument alone**, **inclusion in the pre-training mix seems less likely** — this remains **inference**, not proof.

However, Google **typically does not publicly certify inclusion or exclusion of specific third-party datasets** in proprietary training mixtures. Therefore it is safer **not** to claim absolutes such as **“OPC was definitely not in the training data.”** In writing, **state the uncertainty explicitly in one sentence** and frame LLM baselines as **small-scale sanity checks** rather than a strictly comparable numeric competitor unless you have stronger evidence.

---

## How this folder uses Gemini

Scripts under `gemini/` call the **Gemini Developer API** with **no web-search / grounding tools** in the request payload, and store outputs for offline analysis. Treat any OPC overlap question as **risk disclosure**, not as a solved fact.
