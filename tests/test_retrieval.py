import numpy as np

from medical_multimodal_reasoning.config import CLASSES
from medical_multimodal_reasoning.reasoning.knowledge import KNOWLEDGE
from medical_multimodal_reasoning.reasoning.reasoner import Reasoner
from medical_multimodal_reasoning.reasoning.retrieval import CaseEvidence, CaseIndex, TextIndex, vote


def make_case_index():
    features = np.eye(len(CLASSES), dtype=np.float32).repeat(3, axis=0)
    labels = np.arange(len(CLASSES)).repeat(3)
    paths = np.array([f"img_{i}.png" for i in range(len(labels))])
    return CaseIndex(features, labels, paths)


def make_text_index():
    return TextIndex(KNOWLEDGE, np.eye(len(KNOWLEDGE), dtype=np.float32))


def test_case_search_returns_nearest_class():
    index = make_case_index()
    query = np.zeros(len(CLASSES), dtype=np.float32)
    query[CLASSES.index("TUM")] = 1.0
    results = index.search(query, k=3)
    assert [r.label for r in results] == ["TUM"] * 3
    assert [r.id for r in results] == ["C1", "C2", "C3"]


def test_vote_is_normalised_and_sorted():
    cases = [
        CaseEvidence("C1", "TUM", "a", 0.9),
        CaseEvidence("C2", "TUM", "b", 0.88),
        CaseEvidence("C3", "STR", "c", 0.7),
    ]
    distribution = vote(cases)
    assert next(iter(distribution)) == "TUM"
    assert abs(sum(distribution.values()) - 1.0) < 1e-6


def test_reasoner_answers_with_citations():
    reasoner = Reasoner(make_case_index(), make_text_index(), k_cases=3, k_text=2, threshold=0.6)
    case_query = np.zeros(len(CLASSES), dtype=np.float32)
    case_query[CLASSES.index("LYM")] = 1.0
    text_query = np.zeros(len(KNOWLEDGE), dtype=np.float32)
    text_query[[s.label for s in KNOWLEDGE].index("LYM")] = 1.0
    answer = reasoner.answer(case_query, text_query)
    assert answer.label == "LYM"
    assert not answer.abstained
    assert answer.text_agrees
    assert "[C1" in answer.explanation and "[K4]" in answer.explanation


def test_reasoner_abstains_when_cases_disagree():
    features = np.array([[1.0, 0.0], [1.0, 0.01], [1.0, -0.01]], dtype=np.float32)
    labels = np.array([CLASSES.index("TUM"), CLASSES.index("STR"), CLASSES.index("NORM")])
    index = CaseIndex(features, labels, np.array(["a", "b", "c"]))
    reasoner = Reasoner(index, make_text_index(), k_cases=3, k_text=1, threshold=0.6)
    answer = reasoner.answer(np.array([1.0, 0.0], dtype=np.float32), np.eye(len(KNOWLEDGE))[0])
    assert answer.abstained
    assert answer.label is None
    assert "cannot give a reliable answer" in answer.explanation
