from typing import Literal

from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from extraction import JobRequirement, extract_requirements


class RequirementMatch(BaseModel):
    skill: str
    importance: Literal["required", "preferred"]
    status: Literal["match", "partial", "gap"]
    evidence: str | None = None
    source: str | None = None
    suggested_bullet: str | None = None


class AnalysisResult(BaseModel):
    fit_score: int
    matches: list[RequirementMatch]
    gaps: list[RequirementMatch]


class _Classification(BaseModel):
    status: Literal["match", "partial", "gap"]
    suggested_bullet: str | None = Field(
        default=None,
        description="A rewritten resume bullet tailored to the job posting's phrasing, "
        "only set if status is match or partial",
    )


_STATUS_WEIGHT = {"match": 1.0, "partial": 0.5, "gap": 0.0}


def _classify_requirement(requirement: JobRequirement, vectorstore: FAISS) -> RequirementMatch:
    retrieved = vectorstore.similarity_search(requirement.skill, k=3)
    evidence_text = "\n".join(f"- {d.page_content}" for d in retrieved) or "(no relevant experience found)"

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured_llm = llm.with_structured_output(_Classification)
    prompt = (
        f"Job requirement: {requirement.skill} ({requirement.importance})\n\n"
        f"Candidate's relevant experience (retrieved from their resume/projects):\n{evidence_text}\n\n"
        "Decide if the candidate's experience is a 'match', 'partial' match, or 'gap' for this "
        "requirement. If match or partial, write one tailored resume bullet that truthfully "
        "reflects the candidate's evidence but uses the job posting's terminology. "
        "Never invent experience that isn't in the evidence."
    )
    classification: _Classification = structured_llm.invoke(prompt)

    has_evidence = classification.status != "gap" and retrieved
    return RequirementMatch(
        skill=requirement.skill,
        importance=requirement.importance,
        status=classification.status,
        evidence=evidence_text if has_evidence else None,
        source=retrieved[0].metadata.get("source") if has_evidence else None,
        suggested_bullet=classification.suggested_bullet,
    )


def analyze_job(job_description: str, vectorstore: FAISS) -> AnalysisResult:
    requirements = extract_requirements(job_description)
    results = [_classify_requirement(r, vectorstore) for r in requirements]

    matches = [r for r in results if r.status in ("match", "partial")]
    gaps = [r for r in results if r.status == "gap"]

    def weight(r: RequirementMatch) -> float:
        return 2.0 if r.importance == "required" else 1.0

    total_weight = sum(weight(r) for r in results) or 1.0
    earned = sum(weight(r) * _STATUS_WEIGHT[r.status] for r in results)
    fit_score = round(100 * earned / total_weight)

    return AnalysisResult(fit_score=fit_score, matches=matches, gaps=gaps)


def format_analysis_summary(result: AnalysisResult) -> str:
    lines = [f"Overall fit score: {result.fit_score}/100"]
    lines.append("Matches:")
    for m in result.matches:
        lines.append(f"  - [{m.status}] {m.skill} ({m.importance}) — evidence: {m.evidence}")
    lines.append("Gaps:")
    for g in result.gaps:
        lines.append(f"  - {g.skill} ({g.importance}) — no supporting evidence found")
    return "\n".join(lines)
