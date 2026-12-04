"""Tab 7: Research_IQ Context-Aware Chatbot grounded in all 6 analysis tabs."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import requests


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


def _compact_context_for_llm(analyses: dict[str, Any]) -> str:
    readiness = compute_readiness_summary(analyses)
    c = analyses.get("citation") or {}
    g = analyses.get("grammar") or {}
    n = analyses.get("novelty") or {}
    p = analyses.get("plagiarism") or {}
    t = analyses.get("technical_review") or {}
    q = analyses.get("quality") or {}

    compact = {
        "readiness": readiness,
        "tab1_citation": {
            "total_references": c.get("total_references"),
            "verified": c.get("verified_count"),
            "mismatches": c.get("mismatch_count"),
            "not_found": c.get("not_found_count"),
            "score": c.get("citation_health_score"),
            "top_findings": (c.get("findings") or [])[:8],
        },
        "tab2_grammar": {
            "total_issues": g.get("total_issues"),
            "grammar_score": g.get("grammar_score"),
            "by_type": g.get("by_type"),
            "by_priority": g.get("by_priority"),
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
        },
        "tab6_quality": {
            "figures_detected": q.get("figures_detected"),
            "tables_detected": q.get("tables_detected"),
            "missing_figure_captions": q.get("missing_figure_captions"),
            "missing_table_captions": q.get("missing_table_captions"),
            "low_res_figures": q.get("low_res_figures"),
            "numbering_issues": q.get("numbering_issues_count"),
            "overall_score": q.get("overall_score"),
            "findings": (q.get("findings") or [])[:10],
        },
    }
    return json.dumps(compact, indent=2, default=str)[:14000]


def _try_llm_reply(
    question: str,
    analyses: dict[str, Any],
    history: list[dict[str, str]],
    gemini_key: str | None = None,
    openai_key: str | None = None,
) -> str | None:
    context_json = _compact_context_for_llm(analyses)
    system_instruction = (
        "You are Research_IQ Assistant, an expert academic pre-publication reviewer. "
        "Answer the user's question strictly and accurately using ONLY the 6-tab analysis data provided below. "
        "Cite exact scores, counts, section names, paper titles, and findings from the data. "
        "Keep answers clear, structured with bullet points, and directly actionable.\n\n"
        f"ANALYSIS DATA:\n{context_json}"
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
        f"- Severity breakdown: High = {c.get('high_severity_issues', 0)}, Medium = {c.get('medium_severity_issues', 0)}, Low = {c.get('low_severity_issues', 0)}",
    ]
    findings = c.get("findings") or []
    if findings:
        lines.append("- Key citation findings:")
        for f in findings[:4]:
            lines.append(
                f"  - [{f.get('Severity')}] *{f.get('Category')}*: {f.get('Issues')} — Action: {f.get('Recommended Action')}"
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
    sample = g.get("issues") or []
    if sample:
        lines.append("- Representative issues to fix:")
        for row in sample[:5]:
            lines.append(
                f"  - Page {row.get('Page')}, Para {row.get('Paragraph')} [{row.get('Error Type')}/{row.get('Priority')}]: `{row.get('Mistake')}` → `{row.get('Suggested Correction')}` ({row.get('Explanation')})"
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
    sim_papers = n.get("similar_papers") or []
    if sim_papers:
        lines.append("- Most similar published papers:")
        for sp in sim_papers[:4]:
            lines.append(
                f"  - **{sp.get('Title')}** ({sp.get('Year') or 'N/A'}) — {sp.get('Similarity_Percentage')}% similarity"
            )
    recs = n.get("recommendations") or []
    if recs:
        lines.append(f"- Key recommendation: {recs[0]}")
    return "\n".join(lines)


def _build_plagiarism_section(p: dict[str, Any]) -> str:
    if not p:
        return "**4. Plagiarism Risk Detection:** Not run yet."
    lines = [
        f"**4. Plagiarism Risk Detection (Originality Score: {p.get('overall_originality_score', 0)}%)**",
        f"- Passages searched: **{p.get('passages_searched', 0)}** / {p.get('total_passages', 0)} | Flagged for review: **{p.get('flagged_passages', 0)}**",
        f"- Risk levels (flagged): HIGH = {p.get('high_risk_count', 0)}, MEDIUM = {p.get('medium_risk_count', 0)}, LOW = {p.get('low_risk_count', 0)} | Highest combined indicator: {p.get('highest_similarity_indicator', 0)}%",
    ]
    flagged = [r for r in (p.get("results") or []) if r.get("Flagged for Review")]
    if flagged:
        lines.append("- Top flagged passages:")
        for r in flagged[:4]:
            lines.append(
                f"  - {r.get('Location')} [{r.get('Risk Level')} — {r.get('Combined Similarity Indicator (%)')}%]: matches *{r.get('Matched Research Paper')}* (Semantic: {r.get('Semantic Similarity (%)')}%, Lexical: {r.get('Lexical Similarity (%)')}%, Exact 5-gram: {r.get('Exact Phrase Overlap (%)')}%)"
            )
    else:
        lines.append("- No passages crossed the flagging thresholds.")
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
    sugs = t.get("suggestions") or []
    if sugs:
        lines.append("- Top improvement actions:")
        for s in sugs[:5]:
            lines.append(f"  - *{s['Section']}*: {s['Suggestion']}")
    return "\n".join(lines)


def _build_quality_section(q: dict[str, Any]) -> str:
    if not q:
        return "**6. Figure, Table & Quality Analysis:** Not run yet."
    lines = [
        f"**6. Figure, Table & Quality Analysis (Overall Quality Score: {q.get('overall_score', 0)}%)**",
        f"- Detected **{q.get('figures_detected', 0)}** figure(s) (Score: {q.get('figure_score', 0)}%) and **{q.get('tables_detected', 0)}** table(s) (Score: {q.get('table_score', 0)}%)",
        f"- Issues: Missing figure captions = {q.get('missing_figure_captions', 0)}, Missing table captions = {q.get('missing_table_captions', 0)}, Low-DPI (<300) figures = {q.get('low_res_figures', 0)}, Numbering issues = {q.get('numbering_issues_count', 0)}",
        f"- Auto-regeneration coverage: {q.get('correction_percentage', 0)}% addressed, {q.get('remaining_percentage', 0)}% require manual fix",
    ]
    findings = q.get("findings") or []
    if findings:
        lines.append("- Specific findings:")
        for f in findings[:5]:
            pg = f"Page {f['Page']}" if f.get("Page") else "Document-wide"
            lines.append(f"  - [{f['Type']} / {pg}] **{f['Issue']}**: {f['Details']}")
    return "\n".join(lines)


def answer_question(
    question: str,
    analyses: dict[str, Any],
    history: list[dict[str, str]] | None = None,
    gemini_key: str | None = None,
    openai_key: str | None = None,
) -> dict[str, Any]:
    """Generate an answer grounded across all 6 analysis tabs."""
    history = history or []
    if not any(analyses.get(k) for k in ("citation", "grammar", "novelty", "plagiarism", "technical_review", "quality")):
        return {
            "answer": (
                "No paper has been analyzed yet. Upload a research paper (PDF, DOCX, or TXT) or click "
                "**Load Sample Analysis** in the top bar first, and I will answer any question using the live results from all 6 tabs."
            ),
            "mode": "system",
            "readiness": None,
        }

    llm_answer = _try_llm_reply(question, analyses, history, gemini_key, openai_key)
    readiness = compute_readiness_summary(analyses)
    if llm_answer:
        return {
            "answer": llm_answer,
            "mode": "llm",
            "readiness": readiness,
        }

    q_low = question.lower()
    sections_to_include: list[str] = []

    asks_overall = any(
        w in q_low
        for w in [
            "ready", "publish", "publication", "overall", "summary", "verdict",
            "score", "blocker", "priority", "fix first", "action plan", "report",
            "everything", "all tabs", "test", "weakest", "strongest",
        ]
    )
    asks_citation = any(w in q_low for w in ["citation", "reference", "bib", "doi", "mismatch", "semantic scholar", "crossref"])
    asks_grammar = any(w in q_low for w in ["grammar", "spell", "typo", "writing", "punctuation", "style", "english", "language", "mistake"])
    asks_novelty = any(w in q_low for w in ["novelty", "novel", "originality", "prior", "similar paper", "published paper", "literature", "overlap"])
    asks_plagiarism = any(w in q_low for w in ["plagiarism", "similarity", "flagged", "copy", "passage", "ngram", "lexical", "snippet"])
    asks_tech = any(w in q_low for w in ["technical", "review", "section", "abstract", "introduction", "methodology", "method", "result", "conclusion", "word count", "check"])
    asks_quality = any(w in q_low for w in ["figure", "table", "dpi", "resolution", "caption", "numbering", "regenerate", "quality", "image"])

    # If user asks a broad/unmatched question, provide full multi-tab synthesis
    if not any([asks_overall, asks_citation, asks_grammar, asks_novelty, asks_plagiarism, asks_tech, asks_quality]):
        asks_overall = True

    if asks_overall:
        header = [
            f"### Research_IQ Pre-Publication Synthesis",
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

        # If they didn't specify a single tab, include concise snapshots of all 6 tabs
        if not any([asks_citation, asks_grammar, asks_novelty, asks_plagiarism, asks_tech, asks_quality]):
            asks_citation = asks_grammar = asks_novelty = asks_plagiarism = asks_tech = asks_quality = True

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
        "mode": "analytical-engine",
        "readiness": readiness,
    }
