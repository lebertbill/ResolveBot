"""Policy search (the RAG part).

1. Split policies.md into documents at each "# " title line and read the Document ID line.
2. Join with manifest.json by doc_id. Keep only status == current. Documents whose
   effective_date is after APP_TODAY are kept apart as "upcoming" (mentionable, never cited).
3. Split each document into numbered sections (### §2.1 ...). One section = one search chunk.
4. Rank chunks with BM25 (default) or BM25 + Ollama embeddings fused with
   Reciprocal Rank Fusion (SEARCH_MODE=hybrid).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import httpx

STOPWORDS = set(
    "a an the and or of to in on for is are was were be been it its this that i my me we you your our "
    "do does did can could would should will with at by from as if any have has had how what when which who "
    "there their them they than then so not no yes please about into".split()
)

# Very small set of everyday-word synonyms (language, not policy facts).
SYNONYMS = {
    "send": ["return"], "back": ["return"], "money": ["refund"], "broken": ["defective", "fault"],
    "faulty": ["defective", "fault"], "stopped": ["fault"], "guarantee": ["warranty"],
    "delivery": ["shipping", "delivered"], "postage": ["shipping"], "cost": ["fee"], "charge": ["fee"],
    "late": ["delay", "delayed"], "lost": ["lost", "parcel"], "swap": ["exchange"], "earphones": ["earbuds"],
    "cancel": ["cancellation"], "human": ["support", "person"], "agent": ["support", "person"],
    "take": ["time"], "abroad": ["outside", "international"],
    "usa": ["outside", "international"], "uk": ["outside", "international"], "overseas": ["international"],
}


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in STOPWORDS:
            continue
        out.append(stem(w))
    return out


def stem(w: str) -> str:
    """Crude suffix stripping: returns/returned/returning -> return."""
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def expand_query(query: str) -> list[str]:
    toks = tokenize(query)
    extra = [stem(s) for w in re.findall(r"[a-z]+", query.lower()) for s in SYNONYMS.get(w, [])]
    return toks + extra


@dataclass
class Chunk:
    doc_id: str
    section: str          # "§2.1"
    heading: str          # "Standard return window"
    parent: str           # "Return window"
    doc_title: str
    doc_type: str         # policy | faq
    effective_date: str
    text: str
    tokens: list[str] = field(default_factory=list)

    def search_text(self) -> str:
        return f"{self.doc_title}. {self.parent}. {self.heading}. {self.text}"


def parse_policies(markdown: str) -> dict[str, dict]:
    """{doc_id: {"title", "sections": [(section, heading, parent, text)]}}"""
    docs: dict[str, dict] = {}
    blocks = re.split(r"^# (?!#)", markdown, flags=re.M)
    for block in blocks:
        if not block.strip():
            continue
        title, _, body = block.partition("\n")
        m = re.search(r"\*\*Document ID:\*\*\s*([A-Za-z0-9_]+)", body)
        if not m:
            continue
        doc_id = m.group(1)
        sections = []
        parent = ""
        current: list | None = None
        for line in body.splitlines():
            h = re.match(r"^(#{2,4})\s+(§[\d.]+)\s*(.*)$", line)
            if h:
                level, sec, heading = h.groups()
                if level == "##":
                    parent = heading.strip()
                current = [sec, heading.strip(), parent if level != "##" else "", []]
                sections.append(current)
            elif current is not None:
                current[3].append(line)
        docs[doc_id] = {
            "title": title.strip(),
            "sections": [
                (sec, head, par, "\n".join(lines).strip()) for sec, head, par, lines in sections
            ],
        }
    return docs


class PolicyIndex:
    def __init__(self, policies_path: str, manifest_path: str, today: date,
                 mode: str = "bm25", embed_base_url: str = "", embed_model: str = ""):
        self.today = today
        self.mode = mode
        self.embed_base_url = embed_base_url.rstrip("/")
        self.embed_model = embed_model
        manifest = {d["doc_id"]: d for d in json.loads(Path(manifest_path).read_text(encoding="utf-8"))}
        parsed = parse_policies(Path(policies_path).read_text(encoding="utf-8"))

        self.chunks: list[Chunk] = []      # current and in effect: searchable and citable
        self.upcoming: list[Chunk] = []    # current but effective after APP_TODAY: mention only
        for doc_id, doc in parsed.items():
            meta = manifest.get(doc_id)
            if not meta or meta.get("status") != "current":
                continue  # superseded or unknown documents are never used
            eff = date.fromisoformat(meta["effective_date"])
            for sec, head, par, text in doc["sections"]:
                if not text:
                    continue  # a "## §2" heading with only sub-sections under it
                c = Chunk(doc_id, sec, head, par, meta.get("title", doc["title"]), meta.get("doc_type", "policy"),
                          meta["effective_date"], text)
                # headings are counted twice: they say what the paragraph is about
                c.tokens = tokenize(c.search_text() + " " + head + " " + par)
                (self.chunks if eff <= today else self.upcoming).append(c)

        self.citable = {(c.doc_id, c.section) for c in self.chunks}
        self._fit_bm25(self.chunks + self.upcoming)
        self._embeddings: dict[int, list[float]] | None = None

    # ---------- BM25 ----------
    def _fit_bm25(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.N = len(chunks)
        self.avgdl = sum(len(c.tokens) for c in chunks) / max(self.N, 1)
        df: Counter = Counter()
        for c in chunks:
            df.update(set(c.tokens))
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def bm25(self, query_tokens: list[str], chunk: Chunk) -> float:
        tf = Counter(chunk.tokens)
        dl = len(chunk.tokens)
        score = 0.0
        for t in set(query_tokens):
            if t not in tf:
                continue
            f = tf[t]
            score += self.idf.get(t, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return score

    # ---------- embeddings (hybrid mode) ----------
    def _embed(self, texts: list[str]) -> list[list[float]]:
        r = httpx.post(f"{self.embed_base_url}/api/embed", json={"model": self.embed_model, "input": texts}, timeout=60)
        r.raise_for_status()
        return r.json()["embeddings"]

    def _chunk_embeddings(self, pool: list[Chunk]) -> list[list[float]]:
        """Embeddings are cached on disk, keyed by model + text hash."""
        cache_path = Path(".cache") / f"emb_{re.sub(r'[^a-zA-Z0-9]', '_', self.embed_model)}.json"
        cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        keys = [hashlib.sha1(c.search_text().encode()).hexdigest() for c in pool]
        missing = [i for i, k in enumerate(keys) if k not in cache]
        if missing:
            vecs = self._embed([pool[i].search_text() for i in missing])
            for i, v in zip(missing, vecs):
                cache[keys[i]] = v
            cache_path.parent.mkdir(exist_ok=True)
            cache_path.write_text(json.dumps(cache))
        return [cache[k] for k in keys]

    @staticmethod
    def _cos(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1.0
        nb = math.sqrt(sum(y * y for y in b)) or 1.0
        return dot / (na * nb)

    # ---------- search ----------
    def rank(self, query: str, pool: list[Chunk]) -> list[tuple[float, Chunk]]:
        q = expand_query(query)
        scored = [(self.bm25(q, c), c) for c in pool]
        if self.mode != "hybrid":
            return sorted([s for s in scored if s[0] > 0], key=lambda s: -s[0])

        # Hybrid: Reciprocal Rank Fusion of BM25 rank and embedding rank (k=60 is the usual constant).
        try:
            qv = self._embed([query])[0]
            cv = self._chunk_embeddings(pool)
        except Exception:
            return sorted([s for s in scored if s[0] > 0], key=lambda s: -s[0])  # fall back to BM25
        bm_rank = {id(c): r for r, (_, c) in enumerate(sorted(scored, key=lambda s: -s[0]))}
        sims = [(self._cos(qv, v), c) for v, c in zip(cv, pool)]
        emb_rank = {id(c): r for r, (_, c) in enumerate(sorted(sims, key=lambda s: -s[0]))}
        bm_score = {id(c): s for s, c in scored}
        fused = []
        for c in pool:
            rrf = 1 / (60 + bm_rank[id(c)]) + 1 / (60 + emb_rank[id(c)])
            # keep a chunk only if it has some lexical overlap or is a strong semantic match
            if bm_score[id(c)] > 0 or emb_rank[id(c)] < 3:
                fused.append((rrf, c))
        return sorted(fused, key=lambda s: -s[0])

    def search(self, query: str, k: int = 4) -> dict:
        ranked = self.rank(query, self.chunks)[:k]
        # Policy beats FAQ: list policy paragraphs first, FAQ after.
        ranked.sort(key=lambda s: (s[1].doc_type == "faq",))
        results = [
            {
                "doc_id": c.doc_id,
                "section": c.section,
                "doc_type": c.doc_type,
                "effective_date": c.effective_date,
                "title": f"{c.doc_title}: {c.heading}",
                "text": c.text,
                "score": round(s, 4),
            }
            for s, c in ranked
        ]
        # Upcoming (not yet effective) documents: shown only when they match about as well as
        # the best current paragraph, so an unrelated question never mentions them.
        top = max((self.bm25(expand_query(query), c) for _, c in ranked), default=0.0)
        upcoming = []
        for c in self.upcoming:
            s_up = self.bm25(expand_query(query), c)
            if s_up > 0 and s_up >= 0.6 * top:
                upcoming.append((s_up, c))
        upcoming = [
            {
                "doc_id": c.doc_id, "section": c.section, "effective_date": c.effective_date,
                "note": "NOT IN EFFECT YET. Mention only as a future change with its start date. Never cite.",
                "text": c.text,
            }
            for _, c in sorted(upcoming, key=lambda s: -s[0])[:2]
        ]
        out: dict = {"results": results}
        if upcoming:
            out["upcoming_changes"] = upcoming
        if not results:
            out["note"] = "No current policy covers this."
        return out

