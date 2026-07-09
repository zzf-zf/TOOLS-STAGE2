"""Evidence retrieval interfaces and lightweight adapters."""

import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import Callable, Iterable, List, Mapping, Sequence, Union

from .schemas import AtomicFact, EvidencePassage


RawPassage = Union[EvidencePassage, str, Mapping[str, object]]


def _coerce_passage(item: RawPassage) -> EvidencePassage:
    if isinstance(item, EvidencePassage):
        return item
    if isinstance(item, str):
        return EvidencePassage(text=item)
    return EvidencePassage(
        text=str(item["text"]),
        title=str(item.get("title", "")),
        score=float(item["score"]) if item.get("score") is not None else None,
        metadata=dict(item.get("metadata", {})),
    )


class Retriever(ABC):
    @abstractmethod
    def retrieve(self, fact: AtomicFact, top_k: int = 5) -> List[EvidencePassage]:
        """Return evidence ranked by relevance to one atomic fact."""


class CallableRetriever(Retriever):
    """Adapt an existing search function to the Retriever interface."""

    def __init__(self, search: Callable[[str, int], Sequence[RawPassage]]):
        self.search = search

    def retrieve(self, fact: AtomicFact, top_k: int = 5) -> List[EvidencePassage]:
        return [_coerce_passage(item) for item in self.search(fact.text, top_k)]


class InMemoryRetriever(Retriever):
    """Small dependency-free TF-IDF retriever for tests and prototypes."""

    def __init__(self, passages: Iterable[RawPassage]):
        self.passages = [_coerce_passage(item) for item in passages]
        self.search_texts = [f"{p.title} {p.text}" for p in self.passages]
        self.normalized_search_texts = [
            self._normalize_text(text) for text in self.search_texts
        ]
        self.tokens = [self._tokenize(text) for text in self.search_texts]
        document_frequency = Counter(token for doc in self.tokens for token in set(doc))
        count = max(len(self.passages), 1)
        self.idf = {
            token: math.log((count + 1) / (frequency + 1)) + 1
            for token, frequency in document_frequency.items()
        }

    def retrieve(self, fact: AtomicFact, top_k: int = 5) -> List[EvidencePassage]:
        query = Counter(self._tokenize(fact.text))
        subject = self._extract_subject(fact.text)
        ranked = []
        for passage, passage_text, tokens in zip(
            self.passages, self.normalized_search_texts, self.tokens
        ):
            if subject and not self._contains_subject(subject, passage_text):
                continue
            terms = Counter(tokens)
            score = sum(query[token] * terms[token] * self.idf.get(token, 0.0) for token in query)
            if score > 0:
                ranked.append((score, passage))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [
            EvidencePassage(
                text=passage.text,
                title=passage.title,
                score=score,
                metadata=passage.metadata,
            )
            for score, passage in ranked[:top_k]
        ]

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        lowered = text.lower()
        tokens = re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*|[\u4e00-\u9fff]", lowered)
        chinese_chars = re.findall(r"[\u4e00-\u9fff]", lowered)
        for size in (2, 3, 4):
            tokens.extend(
                "".join(chinese_chars[index : index + size])
                for index in range(0, max(len(chinese_chars) - size + 1, 0))
            )
        return tokens

    @staticmethod
    def _normalize_text(text: str) -> str:
        return re.sub(r"\s+", "", text).lower()

    @classmethod
    def _contains_subject(cls, subject: str, normalized_text: str) -> bool:
        normalized_subject = cls._normalize_text(subject)
        if not normalized_subject:
            return True
        subject_variants = {normalized_subject}
        for marker in ("的核心机制", "的训练语料规模", "的编码结构"):
            if marker in normalized_subject:
                subject_variants.add(normalized_subject.split(marker, 1)[0])
        for suffix in (
            "模型",
            "架构",
            "数据集",
            "benchmark",
            "语言",
            "优化器",
            "大学",
            "实验室",
        ):
            if normalized_subject.endswith(suffix.lower()):
                subject_variants.add(normalized_subject[: -len(suffix)])
        return any(
            len(variant) >= 2 and variant in normalized_text
            for variant in subject_variants
        )

    @staticmethod
    def _extract_subject(text: str) -> str:
        match = re.match(
            r"^(.+?)(?:可以为|可以通过|可以帮助|可以暴露|可以让|可以改善|"
            r"可以|能够|有助于|位于|位在|坐落于|由|是|为|属于|直属|包括|"
            r"不包含|包含|使用|采用|依赖|不依赖|基于|关注|提供|设有|结合|"
            r"创建|会|拥有|随机失活)",
            text.strip(),
            flags=re.IGNORECASE,
        )
        if not match:
            return ""
        subject = match.group(1).strip(" ，,。.!?！？")
        subject = re.sub(
            r"(?:只在|仅在|在)?(?:测试时|训练时|推理时|生成时)$",
            "",
            subject,
        ).strip(" ，,。.!?！？")
        return subject if len(subject) <= 50 else ""
