from __future__ import annotations

import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from fact_verification.afv import AtomicFactValidator  # noqa: E402
from fact_verification.retriever import InMemoryRetriever  # noqa: E402
from fact_verification.schemas import AtomicFact, FactValidation, VerificationReport  # noqa: E402


def test_afv_uses_first_verdict_when_model_explains() -> None:
    assert (
        AtomicFactValidator._parse_label(
            "SUPPORTED\nThe instruction mentioned UNSUPPORTED as an option."
        )
        == "SUPPORTED"
    )
    assert (
        AtomicFactValidator._parse_label(
            "UNSUPPORTED\nThe context mentions supported examples elsewhere."
        )
        == "UNSUPPORTED"
    )


def test_chinese_retriever_matches_supported_subject() -> None:
    retriever = InMemoryRetriever(
        [
            {
                "title": "清华大学所在地",
                "text": "清华大学位于北京市海淀区，北京市是清华大学所在城市。",
            }
        ]
    )
    passages = retriever.retrieve(AtomicFact(text="清华大学位于北京市。"))

    assert [passage.title for passage in passages] == ["清华大学所在地"]


def test_retriever_subject_guard_blocks_unrelated_transformer_evidence() -> None:
    retriever = InMemoryRetriever(
        [
            {
                "title": "Transformer 与自注意力",
                "text": "Transformer 架构使用 self-attention，即自注意力机制。",
            }
        ]
    )
    passages = retriever.retrieve(
        AtomicFact(text="SkyRiver-2 模型包含 96 层 Transformer block.")
    )

    assert passages == []


def test_no_evidence_is_separate_from_evidence_pe() -> None:
    fact = AtomicFact(text="SkyRiver-2 模型包含 96 层 Transformer block.")
    report = VerificationReport(
        answer=fact.text,
        validations=[FactValidation(fact=fact, label="NO_EVIDENCE", evidence=[])],
    )
    data = report.to_dict()

    assert report.evidence_status == "NO_EVIDENCE"
    assert report.evidence_support_score is None
    assert report.pe_evid is None
    assert data["no_evidence_rate"] == 1.0
    assert data["PE_no_evidence"] == 1.0
    assert data["num_no_evidence_facts"] == 1

