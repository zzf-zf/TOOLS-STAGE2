"""Shared data structures for fact verification."""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Union


class TextGenerator(Protocol):
    """A model adapter that returns generated text for a prompt."""

    def generate(self, prompt: str) -> Union[str, tuple]:
        ...


@dataclass(frozen=True)
class AtomicFact:
    text: str
    source_sentence: Optional[str] = None
    fact_id: Optional[str] = None
    validity: str = "VERIFIABLE"
    drop_reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def verifiable(self) -> bool:
        return self.validity.upper() == "VERIFIABLE"


@dataclass(frozen=True)
class EvidencePassage:
    text: str
    title: str = ""
    score: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FactValidation:
    fact: AtomicFact
    label: str
    evidence: List[EvidencePassage]
    confidence: Optional[float] = None
    raw_output: str = ""

    @property
    def supported(self) -> bool:
        """Backward-compatible binary view of the validation label."""
        return self.label.upper() == "SUPPORTED"


@dataclass(frozen=True)
class VerificationReport:
    answer: str
    validations: List[FactValidation]
    route: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    question: Optional[str] = None

    @property
    def score(self) -> Optional[float]:
        """Backward-compatible alias for evidence_support_score."""
        return self.evidence_support_score

    @property
    def evidence_support_score(self) -> Optional[float]:
        """Fraction of evidence-bearing verifiable facts labelled SUPPORTED."""
        evidence_bearing_items = self.evidence_bearing_validations
        if not evidence_bearing_items:
            return None
        return sum(item.supported for item in evidence_bearing_items) / len(evidence_bearing_items)

    @property
    def pe_evid(self) -> Optional[float]:
        """Evidence penalty: one minus the supported-fact fraction."""
        support_score = self.evidence_support_score
        return None if support_score is None else 1.0 - support_score

    @property
    def unsupported_facts(self) -> List[AtomicFact]:
        return [
            item.fact
            for item in self.verifiable_validations
            if item.label.upper() == "UNSUPPORTED"
        ]

    @property
    def verifiable_validations(self) -> List[FactValidation]:
        return [item for item in self.validations if item.fact.verifiable]

    @property
    def evidence_bearing_validations(self) -> List[FactValidation]:
        return [
            item
            for item in self.verifiable_validations
            if item.label.upper() != "NO_EVIDENCE"
        ]

    @property
    def no_evidence_validations(self) -> List[FactValidation]:
        return [
            item
            for item in self.verifiable_validations
            if item.label.upper() == "NO_EVIDENCE"
        ]

    @property
    def evidence_coverage_score(self) -> Optional[float]:
        verifiable_items = self.verifiable_validations
        if not verifiable_items:
            return None
        return len(self.evidence_bearing_validations) / len(verifiable_items)

    @property
    def no_evidence_rate(self) -> Optional[float]:
        coverage = self.evidence_coverage_score
        return None if coverage is None else 1.0 - coverage

    @property
    def pe_no_evidence(self) -> Optional[float]:
        return self.no_evidence_rate

    @property
    def non_verifiable_facts(self) -> List[AtomicFact]:
        return [item.fact for item in self.validations if not item.fact.verifiable]

    @property
    def evidence_status(self) -> str:
        if not self.validations:
            return "NO_ATOMIC_FACTS"
        if not self.verifiable_validations:
            return "NO_VERIFIABLE_FACTS"
        labels = {
            item.label.upper()
            for item in self.verifiable_validations
        }
        if labels == {"NO_EVIDENCE"}:
            return "NO_EVIDENCE"
        if "NO_EVIDENCE" in labels and "UNSUPPORTED" in labels:
            return "MIXED_UNSUPPORTED_NO_EVIDENCE"
        if "NO_EVIDENCE" in labels and "SUPPORTED" in labels:
            return "SUPPORTED_WITH_MISSING_EVIDENCE"
        if self.evidence_support_score == 1.0:
            return "FULLY_SUPPORTED"
        if self.evidence_support_score == 0.0:
            return "UNSUPPORTED"
        return "PARTIALLY_SUPPORTED"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the score and every intermediate pipeline result."""
        atomic_facts = [
            {
                "fact_id": item.fact.fact_id,
                "text": item.fact.text,
                "source_sentence": item.fact.source_sentence,
                "validity": item.fact.validity,
                "drop_reason": item.fact.drop_reason,
                "metadata": item.fact.metadata,
            }
            for item in self.validations
        ]
        retrieved_evidence = [
            {
                "fact_id": item.fact.fact_id,
                "passages": [
                    {
                        "title": passage.title,
                        "text": passage.text,
                        "score": passage.score,
                        "metadata": passage.metadata,
                    }
                    for passage in item.evidence
                ],
            }
            for item in self.validations
        ]
        afv_results = [
            {
                "fact_id": item.fact.fact_id,
                "label": item.label,
                "confidence": item.confidence,
                "raw_output": item.raw_output,
            }
            for item in self.validations
        ]
        return {
            "question": self.question,
            "answer": self.answer,
            "atomic_facts": atomic_facts,
            "retrieved_evidence": retrieved_evidence,
            "afv_results": afv_results,
            "evidence_support_score": self.evidence_support_score,
            "PE_evid": self.pe_evid,
            "evidence_coverage_score": self.evidence_coverage_score,
            "no_evidence_rate": self.no_evidence_rate,
            "PE_no_evidence": self.pe_no_evidence,
            "evidence_status": self.evidence_status,
            "num_atomic_facts": len(self.validations),
            "num_verifiable_facts": len(self.verifiable_validations),
            "num_evidence_bearing_facts": len(self.evidence_bearing_validations),
            "num_supported_facts": sum(
                item.supported for item in self.evidence_bearing_validations
            ),
            "num_unsupported_facts": sum(
                item.label.upper() == "UNSUPPORTED"
                for item in self.evidence_bearing_validations
            ),
            "num_no_evidence_facts": len(self.no_evidence_validations),
            "num_non_verifiable_facts": len(self.non_verifiable_facts),
            "route": self.route,
            "metadata": self.metadata,
        }

    def save_json(self, output_path: Union[str, os.PathLike]) -> Path:
        """Atomically save a complete report as UTF-8 JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_name(f".{path.name}.tmp")
        temporary_path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)
        return path
