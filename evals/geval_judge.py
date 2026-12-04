# Imports `List` type hint
from typing import List
# Imports Pydantic BaseModel and Field for strict rubric scoring outputs
from pydantic import BaseModel, Field
# Imports our Token-Aware Model Router
from src.core.model_router import TokenAwareModelRouter


# Structured Chain-of-Thought G-Eval Rubric returned by the Judge LLM
class GEvalRubricResult(BaseModel):
    # Step-by-step audit trail checking each claim in the draft answer against retrieved chunks
    step_by_step_verification: List[str] = Field(
        description="Claim-by-claim verification against retrieved source chunks."
    )
    # List of any hallucinated statements or fake citations found
    unsupported_claims: List[str] = Field(
        default_factory=list,
        description="Any claims or citations not supported by the source context.",
    )
    # Integer faithfulness score from 1 (hallucinated) to 5 (100% grounded in retrieved chunks)
    faithfulness_score_1_to_5: int = Field(ge=1, le=5)
    # Integer coherence score from 1 (confusing) to 5 (clear, well-structured executive answer)
    coherence_score_1_to_5: int = Field(ge=1, le=5)
    # Specific instructions telling the Synthesizer how to fix hallucinations if score < 4
    repair_instructions: str = Field(default="")


# LLM-as-a-Judge (G-Eval) Quality Gate that blocks hallucinations before answers reach users
class GEvalJudge:
    # System prompt enforcing Chain-of-Thought rubric verification
    SYSTEM_PROMPT = """You are an Enterprise AI Quality Auditor executing G-Eval.
Follow these strict steps before assigning scores:
1. Extract every factual assertion and bracketed citation [DOC_ID::PARENT_ID] from the Candidate Answer.
2. Cross-check each assertion against the Retrieved Context Blocks.
3. Flag any assertion that extrapolates beyond the context or cites a non-existent chunk ID.
4. Score Faithfulness (1-5) and Coherence (1-5). Any fabricated citation caps Faithfulness at 2."""

    # Stores reference to our model router (which automatically assigns `geval_judge` to the 70B model)
    def __init__(self, router: TokenAwareModelRouter):
        self.router = router

    # Audits a candidate answer against the retrieved parent documents
    async def evaluate(self, query: str, context_blocks: List[str], candidate_answer: str) -> dict:
        # Joins all retrieved parent chunks into one reference block
        joined_ctx = "\n\n---\n\n".join(context_blocks) if context_blocks else "NO_CONTEXT"
        # Formats the evaluation prompt
        user_prompt = (
            f"User Question:\n{query}\n\n"
            f"Retrieved Context Blocks:\n{joined_ctx}\n\n"
            f"Candidate Answer:\n{candidate_answer}"
        )

        # Calls the 70B Judge LLM and enforces the `GEvalRubricResult` JSON schema
        rubric, telemetry = await self.router.ainvoke(
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=user_prompt,
            task_type="geval_judge",
            response_schema=GEvalRubricResult,
        )

        # Normalizes 1-to-5 scores onto a standard [0.0, 1.0] scale (score 4 -> 0.75, score 5 -> 1.0)
        faithfulness_norm = round((rubric.faithfulness_score_1_to_5 - 1) / 4.0, 3)
        coherence_norm = round((rubric.coherence_score_1_to_5 - 1) / 4.0, 3)

        # Returns normalized scores, hallucination flags, and judge telemetry
        return {
            "is_faithful": faithfulness_norm >= 0.75 and len(rubric.unsupported_claims) == 0,
            "faithfulness_score": faithfulness_norm,
            "coherence_score": coherence_norm,
            "unsupported_claims": rubric.unsupported_claims,
            "repair_instructions": rubric.repair_instructions,
            "judge_telemetry": telemetry.model_dump(),
        }
