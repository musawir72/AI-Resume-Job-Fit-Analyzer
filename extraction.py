from typing import Literal

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class JobRequirement(BaseModel):
    skill: str = Field(description="A specific skill, technology, or qualification mentioned in the job posting")
    category: str = Field(description="A short category label, e.g. 'language', 'cloud', 'leadership', 'domain'")
    importance: Literal["required", "preferred"] = Field(
        description="Whether the posting marks this as required or merely preferred"
    )


class RequirementList(BaseModel):
    requirements: list[JobRequirement]


def extract_requirements(job_description: str) -> list[JobRequirement]:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured_llm = llm.with_structured_output(RequirementList)
    prompt = (
        "Extract a checklist of distinct skills, technologies, and qualifications from this "
        "job posting. Mark each as 'required' or 'preferred' based on the posting's own wording.\n\n"
        f"Job posting:\n{job_description}"
    )
    result: RequirementList = structured_llm.invoke(prompt)
    return result.requirements
