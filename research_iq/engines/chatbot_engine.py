"""Tab 7: Research_IQ Context-Aware Chatbot grounded in uploaded paper text + all 6 analysis tabs."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .document_parser import (
    clean_text,
    clean_whitespace,
    extract_raw_text,
    extract_sections,
    extract_title,
)


def build_paper_context(filepath: str, filename: str) -> dict[str, Any]:
    """Extract searchable chunks, sections, and metadata from an uploaded paper."""
    raw_text, pages = extract_raw_text(filepath)
    cleaned = clean_text(raw_text)
    title = extract_title(raw_text, filename)
    sections = extract_sections(cleaned)

    chunks: list[dict[str, Any]] = []

    # 1. Section-anchored chunks (high signal for section questions)
    for sec_name, sec_text in sections.items():
        if not sec_text or not sec_text.strip():
            continue
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_whitespace(sec_text)) if len(s.strip()) > 20]
        for i in range(0, len(sentences), 3):
            window = " ".join(sentences[i : i + 3])
            if window:
                chunks.append(
                    {
                        "source": f"Section: {sec_name}",
                        "section": sec_name,
                        "page": None,
                        "text": window,
                    }
                )

    # 2. Page-anchored paragraph chunks (covers full paper including tables/appendices/refs)
    for page_no, page_text in enumerate(pages, start=1):
        paras = [clean_whitespace(p) for p in re.split(r"\n\s*\n|\n(?=[A-Z0-9])", page_text) if len(clean_whitespace(p)) > 30]
        if not paras and clean_whitespace(page_text):
            paras = [clean_whitespace(page_text)]
        for p in paras:
            # Split very long paragraphs into ~500-char segments
            if len(p) > 650:
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if s.strip()]
                buf = ""
                for s in sents:
                    if len(buf) + len(s) > 550 and buf:
                        chunks.append({"source": f"Page {page_no}", "section": None, "page": page_no, "text": buf.strip()})
                        buf = s
                    else:
                        buf = (buf + " " + s).strip()
                if buf:
                    chunks.append({"source": f"Page {page_no}", "section": None, "page": page_no, "text": buf.strip()})
            else:
                chunks.append({"source": f"Page {page_no}", "section": None, "page": page_no, "text": p})

    return {
        "title": title,
        "filename": filename,
        "total_pages": len(pages),
        "sections": sections,
        "chunks": chunks[:250],
    }


def _retrieve_paper_passages(
    question: str, paper_context: dict[str, Any], top_k: int = 5
) -> list[dict[str, Any]]:
    """Retrieve the most relevant chunks from the uploaded paper using TF-IDF + keyword overlap."""
    chunks = paper_context.get("chunks") or []
    if not chunks:
        return []

    texts = [c["text"] for c in chunks]
    q_clean = question.strip()
    if not q_clean:
        return []

    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        mat = vec.fit_transform(texts + [q_clean])
        sims = cosine_similarity(mat[-1], mat[:-1])[0]
    except Exception:
        sims = np.zeros(len(texts))

    q_tokens = set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", q_clean.lower())) - {
        "what", "which", "where", "when", "who", "whom", "whose", "why", "how",
        "this", "that", "these", "those", "paper", "research", "study", "authors",
        "does", "did", "have", "has", "been", "with", "from", "about", "into",
        "there", "their", "they", "tell", "give", "show", "explain", "describe",
    }

    scored: list[tuple[float, dict[str, Any]]] = []
    for idx, chunk in enumerate(chunks):
        c_tokens = set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", chunk["text"].lower()))
        kw_overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
        section_bonus = 0.08 if chunk.get("section") and chunk["section"].lower() in q_clean.lower() else 0.0
        total_score = float(sims[idx]) * 0.70 + kw_overlap * 0.30 + section_bonus
        if total_score > 0.04:
            scored.append((total_score, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)

    # Deduplicate near-identical snippets
    selected: list[dict[str, Any]] = []
    seen_prefixes: set[str] = set()
    for score, ch in scored:
        pref = ch["text"][:90].lower()
        if pref in seen_prefixes:
            continue
        seen_prefixes.add(pref)
        selected.append({**ch, "relevance": round(score, 3)})
        if len(selected) >= top_k:
            break
    return selected


def compute_readiness_summary(analyses: dict[str, Any]) -> dict[str, Any]:
    """Compute an overall pre-publication readiness snapshot across all 6 tabs."""
    citation = analyses.get("citation") or {}
    grammar = analyses.get("grammar") or {}
    novelty = analyses.get("novelty") or {}
    plagiarism = analyses.get("plagiarism") or {}
    tech = analyses.get("technical_review") or {}
    quality = analyses.get("quality") or {}

    scores: dict[str, float] = {}
    if citation:
        scores["Citation Verification"] = float(citation.get("citation_health_score", 0))
    if grammar:
        scores["Grammar & Style"] = float(grammar.get("grammar_score", 0))
    if novelty:
        scores["Novelty Indicator"] = float(novelty.get("estimated_novelty_indicator", 0))
    if plagiarism:
        scores["Originality (Anti-Plagiarism)"] = float(
            plagiarism.get("overall_originality_score", 0)
        )
    if tech:
        scores["Technical Review"] = float(tech.get("overall_score", 0))
    if quality:
        scores["Figure & Table Quality"] = float(quality.get("overall_score", 0))

    avg_score = round(sum(scores.values()) / len(scores), 2) if scores else 0.0

    blockers: list[str] = []
    if citation.get("high_severity_issues", 0) > 0:
        blockers.append(
            f"{citation['high_severity_issues']} high-severity citation metadata/alignment issue(s)"
        )
    if plagiarism.get("high_risk_count", 0) > 0:
        blockers.append(
            f"{plagiarism['high_risk_count']} high-risk plagiarism passage(s) flagged"
        )
    if novelty and novelty.get("estimated_novelty_indicator", 100) < 40:
        blockers.append(
            f"Low estimated novelty ({novelty.get('estimated_novelty_indicator')}%)"
        )
    if tech and tech.get("overall_score", 100) < 60:
        blockers.append(
            f"Technical review score is {tech.get('overall_score')}% ({tech.get('overall_status')})"
        )
    if quality and (
        quality.get("low_res_figures", 0) > 0
        or quality.get("missing_figure_captions", 0) > 0
        or quality.get("missing_table_captions", 0) > 0
    ):
        blockers.append(
            f"Figure/Table issues: {quality.get('low_res_figures', 0)} low-DPI, "
            f"{quality.get('missing_figure_captions', 0)} missing figure captions, "
            f"{quality.get('missing_table_captions', 0)} missing table captions"
        )
    if grammar and grammar.get("total_issues", 0) > 25:
        blockers.append(f"{grammar['total_issues']} grammar/spelling/style issues detected")

    if avg_score >= 80 and not blockers:
        verdict = "Strong — Ready for Pre-Submission Final Proof"
    elif avg_score >= 65:
        verdict = "Moderate — Address Flagged Issues Before Submission"
    else:
        verdict = "Needs Revision — Major Pre-Publication Improvements Required"

    return {
        "overall_readiness_score": avg_score,
        "verdict": verdict,
        "tab_scores": scores,
        "blockers": blockers,
    }


def _compact_context_for_llm(
    analyses: dict[str, Any],
    paper_context: dict[str, Any],
    retrieved_passages: list[dict[str, Any]],
) -> str:
    readiness = compute_readiness_summary(analyses)
    c = analyses.get("citation") or {}
    g = analyses.get("grammar") or {}
    n = analyses.get("novelty") or {}
    p = analyses.get("plagiarism") or {}
    t = analyses.get("technical_review") or {}
    q = analyses.get("quality") or {}

    compact = {
        "paper_metadata": {
            "title": paper_context.get("title"),
            "filename": paper_context.get("filename"),
            "total_pages": paper_context.get("total_pages"),
            "abstract": (paper_context.get("sections") or {}).get("Abstract", "")[:1500],
        },
        "retrieved_relevant_passages": retrieved_passages,
        "readiness": readiness,
        "tab1_citation": {
            "total_references": c.get("total_references"),
            "verified": c.get("verified_count"),
            "mismatches": c.get("mismatch_count"),
            "not_found": c.get("not_found_count"),
            "score": c.get("citation_health_score"),
            "strengths": c.get("strengths"),
            "weaknesses": c.get("weaknesses"),
            "top_findings": (c.get("findings") or [])[:8],
        },
        "tab2_grammar": {
            "total_issues": g.get("total_issues"),
            "grammar_score": g.get("grammar_score"),
            "by_type": g.get("by_type"),
            "by_priority": g.get("by_priority"),
            "strengths": g.get("strengths"),
            "weaknesses": g.get("weaknesses"),
            "sample_issues": (g.get("issues") or [])[:10],
        },
        "tab3_novelty": {
            "title": n.get("research_title"),
            "papers_retrieved": n.get("papers_retrieved"),
            "highest_similarity": n.get("highest_similarity"),
            "avg_top5_similarity": n.get("average_top_5_similarity"),
            "novelty_indicator": n.get("estimated_novelty_indicator"),
            "classification": n.get("classification"),
            "section_wise_similarity": n.get("section_wise_similarity"),
            "strengths": n.get("strengths"),
            "weaknesses": n.get("weaknesses"),
            "top_similar_papers": [
                {
                    "Title": sp.get("Title"),
                    "Year": sp.get("Year"),
                    "Similarity": sp.get("Similarity_Percentage"),
                }
                for sp in (n.get("similar_papers") or [])[:5]
            ],
            "recommendations": n.get("recommendations"),
        },
        "tab4_plagiarism": {
            "passages_searched": p.get("passages_searched"),
            "flagged_passages": p.get("flagged_passages"),
            "high_risk": p.get("high_risk_count"),
            "medium_risk": p.get("medium_risk_count"),
            "low_risk": p.get("low_risk_count"),
            "highest_indicator": p.get("highest_similarity_indicator"),
            "originality_score": p.get("overall_originality_score"),
            "strengths": p.get("strengths"),
            "weaknesses": p.get("weaknesses"),
            "top_matches": [
                {
                    "Location": m.get("Location"),
                    "Matched_Paper": m.get("Matched Research Paper"),
                    "Combined_Pct": m.get("Combined Similarity Indicator (%)"),
                    "Risk": m.get("Risk Level"),
                    "Flagged": m.get("Flagged for Review"),
                }
                for m in (p.get("results") or [])[:6]
            ],
        },
        "tab5_technical_review": {
            "overall_score": t.get("overall_score"),
            "overall_status": t.get("overall_status"),
            "summary_rows": t.get("summary_rows"),
            "suggestions": t.get("suggestions"),
            "strengths": t.get("strengths"),
            "weaknesses": t.get("weaknesses"),
            "patentability_indicator": t.get("patentability_indicator"),
        },
        "tab6_quality": {
            "figures_detected": q.get("figures_detected"),
            "tables_detected": q.get("tables_detected"),
            "missing_figure_captions": q.get("missing_figure_captions"),
            "missing_table_captions": q.get("missing_table_captions"),
            "low_res_figures": q.get("low_res_figures"),
            "numbering_issues": q.get("numbering_issues_count"),
            "overall_score": q.get("overall_score"),
            "strengths": q.get("strengths"),
            "weaknesses": q.get("weaknesses"),
            "findings": (q.get("findings") or [])[:10],
        },
    }
    return json.dumps(compact, indent=2, default=str)[:16000]


def _try_llm_reply(
    question: str,
    analyses: dict[str, Any],
    paper_context: dict[str, Any],
    retrieved_passages: list[dict[str, Any]],
    history: list[dict[str, str]],
    gemini_key: str | None = None,
    openai_key: str | None = None,
) -> str | None:
    context_json = _compact_context_for_llm(analyses, paper_context, retrieved_passages)
    system_instruction = (
        "You are Research_IQ Assistant, an expert academic research assistant and pre-publication reviewer. "
        "Answer ANY question the user asks about the uploaded research paper using BOTH the retrieved paper passages "
        "and the 6-tab analysis data provided below. Cite exact sections, page numbers, paper facts, and 6-tab metrics. "
        "If a specific detail is not present in the retrieved passages or 6-tab data, state that clearly.\n\n"
        f"CONTEXT DATA:\n{context_json}"
    )

    g_key = (gemini_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if g_key:
        try:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.0-flash:generateContent?key={g_key}"
            )
            contents = [
                {"role": "user", "parts": [{"text": system_instruction}]},
            ]
            for msg in history[-6:]:
                role = "user" if msg.get("role") == "user" else "model"
                contents.append({"role": role, "parts": [{"text": msg.get("content", "")}]})
            contents.append({"role": "user", "parts": [{"text": question}]})
            r = requests.post(url, json={"contents": contents}, timeout=20)
            if r.status_code == 200:
                cands = r.json().get("candidates") or []
                if cands:
                    parts = (cands[0].get("content") or {}).get("parts") or []
                    if parts and parts[0].get("text"):
                        return parts[0]["text"]
        except Exception:
            pass

    o_key = (openai_key or os.environ.get("OPENAI_API_KEY") or "").strip()
    if o_key:
        try:
            msgs = [{"role": "system", "content": system_instruction}]
            for msg in history[-6:]:
                msgs.append({"role": msg.get("role", "user"), "content": msg.get("content", "")})
            msgs.append({"role": "user", "content": question})
            r = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {o_key}", "Content-Type": "application/json"},
                json={"model": "gpt-4o-mini", "messages": msgs, "temperature": 0.2},
                timeout=20,
            )
            if r.status_code == 200:
                choices = r.json().get("choices") or []
                if choices:
                    return choices[0]["message"]["content"]
        except Exception:
            pass

    return None


def _build_citation_section(c: dict[str, Any]) -> str:
    if not c:
        return "**1. Citation Analysis:** Not run yet."
    lines = [
        f"**1. Citation Analysis (Health Score: {c.get('citation_health_score', 0)}%)**",
        f"- Total references parsed: **{c.get('total_references', 0)}** (Checked: {c.get('references_checked', 0)}, Verified: {c.get('verified_count', 0)}, Year/Metadata mismatches: {c.get('mismatch_count', 0)}, Not found: {c.get('not_found_count', 0)})",
        f"- In-text citations detected: **{c.get('in_text_citations', {}).get('total_in_text', 0)}**",
    ]
    for f in (c.get("findings") or [])[:4]:
        lines.append(
            f"- [{f.get('Severity')}] *{f.get('Category')}*: {f.get('Issues')} — Action: {f.get('Recommended Action')}"
        )
    return "\n".join(lines)


def _build_grammar_section(g: dict[str, Any]) -> str:
    if not g:
        return "**2. Grammar & Language Analysis:** Not run yet."
    lines = [
        f"**2. Grammar & Language Analysis (Score: {g.get('grammar_score', 0)}%)**",
        f"- Total issues detected: **{g.get('total_issues', 0)}** across {g.get('paragraphs_analyzed', 0)} paragraphs ({g.get('error_rate_per_100_words', 0)} issues / 100 words)",
        f"- Breakdown by type: `{g.get('by_type', {})}` | By priority: `{g.get('by_priority', {})}`",
    ]
    for row in (g.get("issues") or [])[:5]:
        lines.append(
            f"- Page {row.get('Page')}, Para {row.get('Paragraph')} [{row.get('Error Type')}/{row.get('Priority')}]: `{row.get('Mistake')}` → `{row.get('Suggested Correction')}` ({row.get('Explanation')})"
        )
    return "\n".join(lines)


def _build_novelty_section(n: dict[str, Any]) -> str:
    if not n:
        return "**3. Novelty Analysis:** Not run yet."
    lines = [
        f"**3. Novelty Analysis (Estimated Novelty: {n.get('estimated_novelty_indicator', 0)}% — {n.get('classification', 'N/A')})**",
        f"- Compared against **{n.get('papers_retrieved', 0)}** published papers (Highest similarity: {n.get('highest_similarity', 0)}%, Top-5 avg: {n.get('average_top_5_similarity', 0)}%, Combined: {n.get('combined_similarity_estimate', 0)}%)",
        f"- Section-wise max similarity: `{n.get('section_wise_similarity', {})}`",
    ]
    for sp in (n.get("similar_papers") or [])[:4]:
        lines.append(
            f"- **{sp.get('Title')}** ({sp.get('Year') or 'N/A'}) — {sp.get('Similarity_Percentage')}% similarity"
        )
    return "\n".join(lines)


def _build_plagiarism_section(p: dict[str, Any]) -> str:
    if not p:
        return "**4. Plagiarism Risk Detection:** Not run yet."
    lines = [
        f"**4. Plagiarism Risk Detection (Originality Score: {p.get('overall_originality_score', 0)}%)**",
        f"- Passages searched: **{p.get('passages_searched', 0)}** / {p.get('total_passages', 0)} | Flagged for review: **{p.get('flagged_passages', 0)}** (HIGH: {p.get('high_risk_count', 0)}, MEDIUM: {p.get('medium_risk_count', 0)}, LOW: {p.get('low_risk_count', 0)})",
    ]
    flagged = [r for r in (p.get("results") or []) if r.get("Flagged for Review")]
    for r in flagged[:4]:
        lines.append(
            f"- {r.get('Location')} [{r.get('Risk Level')} — {r.get('Combined Similarity Indicator (%)')}%]: matches *{r.get('Matched Research Paper')}*"
        )
    return "\n".join(lines)


def _build_technical_section(t: dict[str, Any]) -> str:
    if not t:
        return "**5. Automated Technical Review:** Not run yet."
    lines = [
        f"**5. Automated Technical Review (Overall Score: {t.get('overall_score', 0)}% — {t.get('overall_status', 'N/A')})**",
    ]
    for row in t.get("summary_rows") or []:
        lines.append(
            f"- **{row['Section']}** ({row['Weight']}): {row['Quality Score (%)']}% ({row['Status']}) — {row['Word Count']} words, {row['Passed Checks']}/{row['Total Checks']} checks passed"
        )
    pat = t.get("patentability_indicator")
    if pat:
        lines.append(
            f"- **Patentability Indicator:** Innovation Level = **{pat.get('innovation_level')}**, Commercial Potential = **{pat.get('commercial_potential')}** — *{pat.get('recommendation')}*"
        )
    return "\n".join(lines)


def _build_quality_section(q: dict[str, Any]) -> str:
    if not q:
        return "**6. Figure, Table & Quality Analysis:** Not run yet."
    lines = [
        f"**6. Figure, Table & Quality Analysis (Overall Quality Score: {q.get('overall_score', 0)}%)**",
        f"- Detected **{q.get('figures_detected', 0)}** figure(s) (Score: {q.get('figure_score', 0)}%) and **{q.get('tables_detected', 0)}** table(s) (Score: {q.get('table_score', 0)}%)",
        f"- Issues: Missing figure captions = {q.get('missing_figure_captions', 0)}, Missing table captions = {q.get('missing_table_captions', 0)}, Low-DPI (<300) figures = {q.get('low_res_figures', 0)}, Numbering issues = {q.get('numbering_issues_count', 0)}",
    ]
    for f in (q.get("findings") or [])[:5]:
        pg = f"Page {f['Page']}" if f.get("Page") else "Document-wide"
        lines.append(f"- [{f['Type']} / {pg}] **{f['Issue']}**: {f['Details']}")
    return "\n".join(lines)


def _build_strengths_weaknesses_answer(analyses: dict[str, Any]) -> str:
    tab_labels = [
        ("citation", "1. Citation Analysis"),
        ("grammar", "2. Grammar & Style"),
        ("novelty", "3. Novelty Analysis"),
        ("plagiarism", "4. Plagiarism Risk"),
        ("technical_review", "5. Automated Technical Review"),
        ("quality", "6. Figure & Table Quality"),
    ]
    parts = ["### Strengths & Weaknesses Across All 6 Engines"]
    for key, label in tab_labels:
        data = analyses.get(key) or {}
        if not data:
            continue
        s_list = data.get("strengths") or []
        w_list = data.get("weaknesses") or []
        parts.append(f"**{label}**")
        if s_list:
            parts.append("- **Strengths:** " + "; ".join(s_list))
        if w_list:
            parts.append("- **Weaknesses:** " + "; ".join(w_list))
    return "\n".join(parts)


def _answer_from_paper_content(
    question: str,
    paper_context: dict[str, Any],
    analyses: dict[str, Any],
    retrieved: list[dict[str, Any]],
) -> str:
    """Synthesize a direct answer to any question about the uploaded paper's content."""
    q_low = question.lower()
    sections = paper_context.get("sections") or {}
    title = paper_context.get("title") or analyses.get("novelty", {}).get("research_title") or paper_context.get("filename") or "Uploaded Manuscript"
    novelty = analyses.get("novelty") or {}
    keywords = novelty.get("keywords") or []

    blocks: list[str] = []

    # Direct section lookups when specifically requested
    for sec_name, aliases in [
        ("Abstract", ["abstract", "summary", "summarize", "overview", "what is this paper about", "topic", "main idea"]),
        ("Introduction", ["introduction", "background", "problem statement", "research gap", "motivation"]),
        ("Methodology", ["methodology", "methods", "method", "algorithm", "model", "dataset", "architecture", "experimental setup", "procedure", "how does it work", "approach"]),
        ("Results", ["results", "findings", "accuracy", "precision", "recall", "f1", "performance", "metrics", "evaluation", "outcome"]),
        ("Conclusion", ["conclusion", "conclusions", "future work", "limitation", "limitations", "takeaway"]),
    ]:
        if any(a in q_low for a in aliases) and sections.get(sec_name):
            sec_snippet = clean_whitespace(sections[sec_name])[:900]
            blocks.append(f"### From the Paper's **{sec_name}** Section\n{sec_snippet}" + ("…" if len(sections[sec_name]) > 900 else ""))
            break

    # Title / metadata query
    if any(w in q_low for w in ["title", "name of the paper", "called"]):
        blocks.append(f"**Paper Title:** {title}")

    # Patentability query
    if any(w in q_low for w in ["patent", "patentability", "commercial", "filing", "file a patent", "innovation level", "ip"]):
        pat = (analyses.get("technical_review") or {}).get("patentability_indicator")
        if pat:
            pat_lines = [
                "### Patentability & Innovation Assessment",
                f"- **Innovation Level:** **{pat.get('innovation_level')}**",
                f"- **Commercial Potential:** **{pat.get('commercial_potential')}**",
                f"- **Recommendation:** **{pat.get('recommendation')}**",
            ]
            for sig in pat.get("signals_detected") or []:
                pat_lines.append(f"- {sig}")
            if novelty:
                pat_lines.append(f"- **Estimated Novelty Indicator (Tab 3):** {novelty.get('estimated_novelty_indicator')}% ({novelty.get('classification')})")
            blocks.append("\n".join(pat_lines))

    # Retrieved passages matching the exact user question
    if retrieved:
        pass_lines = [f"### Direct Evidence Found in *{title}*"]
        for item in retrieved[:4]:
            pass_lines.append(f"- **[{item['source']}]** {item['text']}")
        blocks.append("\n".join(pass_lines))
    elif not blocks:
        # Honest fallback describing what the paper actually contains
        avail_secs = [k for k, v in sections.items() if v and v.strip()]
        blocks.append(
            f"I searched **{title}** ({paper_context.get('total_pages', 1)} page(s)) and did not find an exact passage matching \"{question}\"."
        )
        if sections.get("Abstract"):
            blocks.append(f"**Paper Abstract:** {clean_whitespace(sections['Abstract'])[:600]}")
        if keywords:
            blocks.append(f"**Key Topics Extracted:** {', '.join(keywords)}")
        if avail_secs:
            blocks.append(f"**Detected Sections:** {', '.join(avail_secs)}")

    return "\n\n".join(blocks)


def answer_question(
    question: str,
    analyses: dict[str, Any],
    history: list[dict[str, str]] | None = None,
    gemini_key: str | None = None,
    openai_key: str | None = None,
    paper_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Answer ANY question grounded in the uploaded paper's text AND all 6 analysis tabs."""
    history = history or []
    paper_context = paper_context or {}

    if not any(analyses.get(k) for k in ("citation", "grammar", "novelty", "plagiarism", "technical_review", "quality")):
        return {
            "answer": (
                "No paper has been analyzed yet. Upload a research paper (PDF, DOCX, or TXT) or click "
                "**Load Sample (.pkl)** in the top bar first, and I will answer any question about the paper and all 6 analyses."
            ),
            "mode": "system",
            "readiness": None,
        }

    retrieved = _retrieve_paper_passages(question, paper_context, top_k=5)
    llm_answer = _try_llm_reply(
        question, analyses, paper_context, retrieved, history, gemini_key, openai_key
    )
    readiness = compute_readiness_summary(analyses)
    if llm_answer:
        return {
            "answer": llm_answer,
            "mode": "llm",
            "readiness": readiness,
        }

    q_low = question.lower()
    sections_to_include: list[str] = []

    asks_strengths_weaknesses = any(w in q_low for w in ["strength", "weakness", "pros", "cons", "strong point", "weak point"])
    asks_overall = any(
        w in q_low
        for w in [
            "ready", "publish", "publication", "overall", "verdict",
            "readiness", "blocker", "fix first", "action plan", "all tabs",
        ]
    )
    asks_citation = any(w in q_low for w in ["citation", "reference", "bib", "doi", "mismatch", "semantic scholar", "crossref"])
    asks_grammar = any(w in q_low for w in ["grammar", "spell", "typo", "punctuation", "style", "mistake"])
    asks_novelty = any(w in q_low for w in ["novelty", "novel", "prior", "similar paper", "published paper", "overlap"])
    asks_plagiarism = any(w in q_low for w in ["plagiarism", "flagged", "copy", "ngram", "lexical", "snippet", "originality"])
    asks_tech = any(w in q_low for w in ["technical review", "checklist", "word count", "patent", "patentability", "commercial", "filing"])
    asks_quality = any(w in q_low for w in ["figure", "table", "dpi", "resolution", "caption", "numbering", "regenerate"])

    asks_paper_content = any(
        w in q_low
        for w in [
            "what", "how", "why", "who", "when", "where", "which", "explain", "describe",
            "summarize", "summary", "abstract", "dataset", "data", "method", "algorithm",
            "model", "accuracy", "result", "conclusion", "limitation", "future", "title",
            "author", "topic", "problem", "gap", "mention", "say", "about", "does", "use",
        ]
    )

    if asks_strengths_weaknesses:
        sections_to_include.append(_build_strengths_weaknesses_answer(analyses))

    if asks_overall:
        header = [
            "### Research_IQ Pre-Publication Synthesis",
            f"- **Overall Readiness Score:** **{readiness['overall_readiness_score']}%** — *{readiness['verdict']}*",
            "- **Tab Scores:** " + ", ".join(f"{k}: **{v}%**" for k, v in readiness["tab_scores"].items()),
        ]
        if readiness["blockers"]:
            header.append("- **Key Publication Blockers:**")
            for b in readiness["blockers"]:
                header.append(f"  - {b}")
        else:
            header.append("- **Key Publication Blockers:** No critical blockers detected across the 6 checks.")
        sections_to_include.append("\n".join(header))

    # Answer directly from uploaded paper content whenever the user asks a paper-focused or open question
    if asks_paper_content or not any([asks_overall, asks_citation, asks_grammar, asks_novelty, asks_plagiarism, asks_tech, asks_quality, asks_strengths_weaknesses]):
        paper_ans = _answer_from_paper_content(question, paper_context, analyses, retrieved)
        if paper_ans:
            sections_to_include.append(paper_ans)

    if asks_citation:
        sections_to_include.append(_build_citation_section(analyses.get("citation") or {}))
    if asks_grammar:
        sections_to_include.append(_build_grammar_section(analyses.get("grammar") or {}))
    if asks_novelty:
        sections_to_include.append(_build_novelty_section(analyses.get("novelty") or {}))
    if asks_plagiarism:
        sections_to_include.append(_build_plagiarism_section(analyses.get("plagiarism") or {}))
    if asks_tech:
        sections_to_include.append(_build_technical_section(analyses.get("technical_review") or {}))
    if asks_quality:
        sections_to_include.append(_build_quality_section(analyses.get("quality") or {}))

    return {
        "answer": "\n\n".join(sections_to_include),
        "mode": "paper-qa-engine",
        "readiness": readiness,
        "retrieved_sources": [r["source"] for r in retrieved[:4]],
    }
