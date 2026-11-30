import os
from dataclasses import asdict, dataclass, field

import numpy as np

from medical_multimodal_reasoning.config import CLASS_NAMES
from medical_multimodal_reasoning.reasoning.retrieval import (
    CaseEvidence,
    CaseIndex,
    TextEvidence,
    TextIndex,
    vote,
)

DEFAULT_QUESTION = "Which tissue type is shown in this H&E image patch?"


@dataclass
class Answer:
    question: str
    label: str | None
    confidence: float
    abstained: bool
    text_agrees: bool
    explanation: str
    cases: list[CaseEvidence] = field(default_factory=list)
    snippets: list[TextEvidence] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class Reasoner:
    def __init__(
        self,
        case_index: CaseIndex,
        text_index: TextIndex,
        k_cases: int = 5,
        k_text: int = 2,
        threshold: float = 0.6,
        llm: "LLMClient | None" = None,
    ) -> None:
        self.case_index = case_index
        self.text_index = text_index
        self.k_cases = k_cases
        self.k_text = k_text
        self.threshold = threshold
        self.llm = llm

    def answer(self, case_query: np.ndarray, text_query: np.ndarray, question: str = DEFAULT_QUESTION) -> Answer:
        cases = self.case_index.search(case_query, self.k_cases)
        snippets = self.text_index.search(text_query, self.k_text)
        distribution = vote(cases)
        label, confidence = next(iter(distribution.items()))
        text_agrees = snippets[0].label == label
        abstained = confidence < self.threshold
        answer = Answer(
            question=question,
            label=None if abstained else label,
            confidence=confidence,
            abstained=abstained,
            text_agrees=text_agrees,
            explanation="",
            cases=cases,
            snippets=snippets,
        )
        answer.explanation = self.llm.explain(answer, label) if self.llm else template_explanation(answer, label)
        return answer


def template_explanation(answer: Answer, voted: str) -> str:
    supporting = [case.id for case in answer.cases if case.label == voted]
    top_text = answer.snippets[0]
    if answer.abstained:
        labels = ", ".join(sorted({case.label for case in answer.cases}))
        return (
            f"I cannot give a reliable answer: the most similar reference cases disagree ({labels}), "
            f"and the strongest class reaches only {answer.confidence:.2f} confidence."
        )
    parts = [
        f"The patch most likely shows {CLASS_NAMES[voted]} ({voted}), with confidence {answer.confidence:.2f}.",
        (
            f"{len(supporting)} of the {len(answer.cases)} most similar reference cases are {voted} "
            f"[{', '.join(supporting)}]."
        ),
    ]
    if answer.text_agrees:
        parts.append(f"The image also matches the description: \"{top_text.text}\" [{top_text.id}].")
    else:
        parts.append(
            f"However, the closest text description refers to {CLASS_NAMES[top_text.label]} [{top_text.id}], "
            "so the answer should be checked."
        )
    return " ".join(parts)


class LLMClient:
    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> "LLMClient | None":
        base_url = os.environ.get("MMR_LLM_BASE_URL")
        model = os.environ.get("MMR_LLM_MODEL")
        if not base_url or not model:
            return None
        return cls(base_url, model, os.environ.get("MMR_LLM_API_KEY", ""))

    def explain(self, answer: Answer, voted: str) -> str:
        import httpx

        evidence = "\n".join(
            [f"[{c.id}] reference case labelled {c.label}, similarity {c.similarity:.3f}" for c in answer.cases]
            + [f"[{s.id}] ({s.label}) {s.text} (similarity {s.similarity:.3f})" for s in answer.snippets]
        )
        decision = (
            "The system abstained because the evidence is inconsistent."
            if answer.abstained
            else f"The system's answer is {voted} with confidence {answer.confidence:.2f}."
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You explain decisions of a histopathology image retrieval system. Use only the evidence "
                    "provided, cite evidence ids in square brackets, do not add medical facts that are not in the "
                    "evidence, and answer in at most three sentences. This is a research prototype, not a diagnosis."
                ),
            },
            {"role": "user", "content": f"Question: {answer.question}\n{decision}\nEvidence:\n{evidence}"},
        ]
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            json={"model": self.model, "messages": messages, "temperature": 0},
            headers=headers,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
