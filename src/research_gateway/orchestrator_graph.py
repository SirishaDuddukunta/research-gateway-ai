# Imports `operator` so parallel Map-Reduce workers can safely append results into one shared list
import operator
# Imports Python typing helpers
from typing import TypedDict, List, Dict, Any, Annotated, Literal, Optional
# Imports Pydantic BaseModel and Field for structured Intent Router decisions
from pydantic import BaseModel, Field
# Imports LangGraph core building blocks (`StateGraph`, `START`, `END`)
from langgraph.graph import StateGraph, START, END
# Imports LangGraph `Send` API for dynamic parallel fan-out (Map-Reduce)
from langgraph.types import Send
# Imports PostgreSQL checkpointer so LangGraph saves every node transition to Postgres
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
# Imports all our subsystem engines
from src.core.model_router import TokenAwareModelRouter
from src.core.semantic_cache import MultiTierSemanticCache
from src.research_gateway.hybrid_retriever import EnterpriseHybridRetriever
from src.research_gateway.mcp_agent import EnterpriseMCPToolAgent
from src.research_gateway.a2a_protocol import A2AProtocolCoordinator
from evals.geval_judge import GEvalJudge


# Structured decision output produced by the Intent Clarifier node
class IntentPlan(BaseModel):
    # Which branch of the LangGraph workflow to execute next
    route: Literal["clarify", "parallel_map_reduce_rag", "mcp_tool", "a2a_delegate"]
    # Follow-up question asked to the user if `route == "clarify"`
    clarification_question: str = Field(default="")
    # List of 2-4 sub-questions searched in parallel if `route == "parallel_map_reduce_rag"`
    decomposed_sub_queries: List[str] = Field(default_factory=list)
    # Name of the MCP tool to run if `route == "mcp_tool"`
    mcp_tool_name: str = Field(default="")
    # Arguments dictionary passed to the MCP tool
    mcp_tool_args: Dict[str, Any] = Field(default_factory=dict)
    # Target peer agent ID if `route == "a2a_delegate"`
    a2a_peer_id: str = Field(default="")


# Shared State dictionary passed from node to node (and saved in PostgreSQL checkpoints)
class ResearchGatewayState(TypedDict):
    query: str
    tenant_id: str
    user_roles: List[str]
    department: Optional[str]
    route: str
    clarification_question: str
    sub_queries: List[str]
    mcp_tool_name: str
    mcp_tool_args: Dict[str, Any]
    a2a_peer_id: str
    cache_hit: bool
    cache_metadata: Dict[str, Any]
    # `Annotated[..., operator.add]` merges lists returned by parallel `map_rag_worker` tasks automatically!
    mapped_rag_results: Annotated[List[Dict[str, Any]], operator.add]
    # Accumulates cost & latency telemetry for every LLM call in the trajectory
    routing_ledger: Annotated[List[Dict[str, Any]], operator.add]
    external_agent_output: Dict[str, Any]
    draft_answer: str
    citations: List[str]
    geval_report: Dict[str, Any]
    retry_count: int
    final_answer: str


# Input state sent to each individual parallel Map worker via LangGraph `Send()`
class MapSubQueryWorkerState(TypedDict):
    sub_query: str
    tenant_id: str
    user_roles: List[str]
    department: Optional[str]


# Main Stateful Multi-Agent Orchestrator class
class ResearchGatewayOrchestrator:
    # Connects all subsystems and compiles the LangGraph state machine with Postgres checkpointing
    def __init__(
        self,
        router: TokenAwareModelRouter,
        cache: MultiTierSemanticCache,
        retriever: EnterpriseHybridRetriever,
        mcp_agent: EnterpriseMCPToolAgent,
        a2a_coordinator: A2AProtocolCoordinator,
        geval_judge: GEvalJudge,
        checkpointer: AsyncPostgresSaver,
    ):
        self.router = router
        self.cache = cache
        self.retriever = retriever
        self.mcp = mcp_agent
        self.a2a = a2a_coordinator
        self.geval = geval_judge
        self.checkpointer = checkpointer
        # Compiles the graph once at startup
        self.graph = self._compile_graph()

    # Wires all nodes and conditional routing edges into a stateful LangGraph workflow
    def _compile_graph(self):
        # Creates a new StateGraph typed with `ResearchGatewayState`
        builder = StateGraph(ResearchGatewayState)

        # Registers all 7 processing stations (Nodes)
        builder.add_node("security_and_cache_gate", self.security_and_cache_gate_node)
        builder.add_node("intent_clarifier", self.intent_clarifier_node)
        builder.add_node("map_rag_worker", self.map_rag_worker_node)
        builder.add_node("mcp_tool_node", self.mcp_tool_node)
        builder.add_node("a2a_delegation_node", self.a2a_delegation_node)
        builder.add_node("reduce_synthesizer", self.reduce_synthesizer_node)
        builder.add_node("geval_gate", self.geval_gate_node)

        # Entry point: every request starts at `security_and_cache_gate`
        builder.add_edge(START, "security_and_cache_gate")
        # If Redis cache hits, exit immediately (<80ms); otherwise proceed to `intent_clarifier`
        builder.add_conditional_edges(
            "security_and_cache_gate",
            lambda s: "cache_hit_exit" if s.get("cache_hit") else "intent_clarifier",
            {"cache_hit_exit": END, "intent_clarifier": "intent_clarifier"},
        )
        # Intent Clarifier routes dynamically to parallel RAG workers, MCP tools, A2A peers, or Clarify
        builder.add_conditional_edges(
            "intent_clarifier",
            self._route_after_intent,
            ["map_rag_worker", "mcp_tool_node", "a2a_delegation_node", "reduce_synthesizer"],
        )
        # All specialist branches converge into `reduce_synthesizer`
        builder.add_edge("map_rag_worker", "reduce_synthesizer")
        builder.add_edge("mcp_tool_node", "reduce_synthesizer")
        builder.add_edge("a2a_delegation_node", "reduce_synthesizer")
        # Synthesizer sends its draft to `geval_gate` for hallucination auditing
        builder.add_edge("reduce_synthesizer", "geval_gate")
        # G-Eval either approves the answer (END) or loops back to `reduce_synthesizer` to self-correct
        builder.add_conditional_edges(
            "geval_gate",
            self._route_after_geval,
            {"approved": END, "self_correct": "reduce_synthesizer"},
        )

        # Compiles the graph with PostgreSQL persistence (`checkpointer`)
        return builder.compile(checkpointer=self.checkpointer)

    # NODE 1: Redacts PII, blocks prompt injections, and checks L1/L2 Redis Semantic Cache
    async def security_and_cache_gate_node(self, state: ResearchGatewayState) -> Dict[str, Any]:
        # Masks any emails or SSNs in the incoming query
        clean_query = self.mcp.redact_pii(state["query"])
        # Blocks prompt injection attacks immediately
        self.mcp.scan_for_prompt_injection(clean_query)

        # Checks Redis L1 Exact Hash and L2 Vector HNSW cache scoped to user's RBAC roles
        cached = await self.cache.get(
            query=clean_query,
            tenant_id=state["tenant_id"],
            user_roles=state["user_roles"],
        )
        # On a cache hit, populate `final_answer` so the graph exits at END in <80ms
        if cached:
            return {
                "query": clean_query,
                "cache_hit": True,
                "cache_metadata": cached["cache_metadata"],
                "final_answer": cached["final_answer"],
                "citations": cached.get("citations", []),
                "geval_report": cached.get("geval_report", {}),
            }

        # On a cache miss, continue to the Intent Clarifier
        return {"query": clean_query, "cache_hit": False, "cache_metadata": {"hit": False}, "retry_count": 0}

    # NODE 2: Uses the fast 8B LLM to classify intent and split complex questions into sub-queries
    async def intent_clarifier_node(self, state: ResearchGatewayState) -> Dict[str, Any]:
        sys_prompt = (
            "You are the Principal Intent Router for Research Gateway AI.\n"
            "Classify the user query into one of 4 routes:\n"
            "1. 'clarify': Query is under-specified (e.g., 'fix the error' with no context).\n"
            "2. 'mcp_tool': Query asks for live cluster SLO telemetry, vector index freshness, or live incident status.\n"
            "3. 'a2a_delegate': Query asks to extract structured JSON from an invoice/contract ('ingestiq_extraction_agent') "
            "or run Text-to-SQL / Graph analytics ('graphbridger_sql_agent').\n"
            "4. 'parallel_map_reduce_rag': Technical/architecture/policy research question. Decompose into 2-3 orthogonal sub-queries."
        )
        plan, telemetry = await self.router.ainvoke(
            system_prompt=sys_prompt,
            user_prompt=state["query"],
            task_type="intent_routing",
            response_schema=IntentPlan,
        )
        return {
            "route": plan.route,
            "clarification_question": plan.clarification_question,
            "sub_queries": (plan.decomposed_sub_queries or [state["query"]])[:4],
            "mcp_tool_name": plan.mcp_tool_name,
            "mcp_tool_args": plan.mcp_tool_args,
            "a2a_peer_id": plan.a2a_peer_id,
            "routing_ledger": [telemetry.model_dump()],
        }

    # NODE 3 (MAP STEP): Runs Hybrid RAG + RBAC + Cross-Encoder Reranking for one sub-query
    async def map_rag_worker_node(self, state: MapSubQueryWorkerState) -> Dict[str, Any]:
        chunks = await self.retriever.retrieve_and_rerank(
            query=state["sub_query"],
            tenant_id=state["tenant_id"],
            user_roles=state["user_roles"],
            department=state.get("department"),
            top_k_prefetch=20,
            top_k_final=3,
        )
        return {"mapped_rag_results": [{"sub_query": state["sub_query"], "retrieved_parents": chunks}]}

    # NODE 4: Executes scoped MCP operational tools
    async def mcp_tool_node(self, state: ResearchGatewayState) -> Dict[str, Any]:
        tool_name = state.get("mcp_tool_name") or "get_cluster_slo_telemetry"
        res = await self.mcp.execute_tool(
            tool_name=tool_name,
            arguments=state.get("mcp_tool_args", {}),
            user_roles=state["user_roles"],
        )
        return {"external_agent_output": res.model_dump()}

    # NODE 5: Delegates specialized tasks to peer agents via Google A2A JSON-RPC 2.0
    async def a2a_delegation_node(self, state: ResearchGatewayState) -> Dict[str, Any]:
        peer_id = state.get("a2a_peer_id") or "graphbridger_sql_agent"
        a2a_res = await self.a2a.delegate_task_to_peer(
            peer_agent_id=peer_id,
            user_query=state["query"],
            tenant_id=state["tenant_id"],
            user_roles=state["user_roles"],
        )
        return {"external_agent_output": a2a_res}

    # NODE 6 (REDUCE STEP): Deduplicates Parent documents and synthesizes a strictly cited answer
    async def reduce_synthesizer_node(self, state: ResearchGatewayState) -> Dict[str, Any]:
        # Handles under-specified queries by returning the clarification question
        if state["route"] == "clarify":
            q = state.get("clarification_question") or "Could you clarify the target service or document scope?"
            return {"draft_answer": q, "final_answer": q, "citations": []}

        # Summarizes MCP or A2A tool payloads
        if state["route"] in {"mcp_tool", "a2a_delegate"}:
            ext_payload = state.get("external_agent_output", {})
            ans, telemetry = await self.router.ainvoke(
                system_prompt="Summarize the verified operational or peer-agent payload concisely.",
                user_prompt=f"Query: {state['query']}\nPayload: {ext_payload}",
                task_type="general",
            )
            return {
                "draft_answer": ans,
                "final_answer": ans,
                "citations": [f"[{state['route'].upper()}]"],
                "routing_ledger": [telemetry.model_dump()],
            }

        # Deduplicates Parent chunks retrieved across all parallel Map workers
        unique_parents: Dict[str, Dict[str, Any]] = {}
        for mapped in state.get("mapped_rag_results", []):
            for chunk in mapped.get("retrieved_parents", []):
                p_id = chunk["parent_id"]
                if p_id not in unique_parents or chunk["rerank_score"] > unique_parents[p_id]["rerank_score"]:
                    unique_parents[p_id] = chunk

        # Keeps the Top-5 highest-scoring Parent sections
        sorted_parents = sorted(unique_parents.values(), key=lambda x: x["rerank_score"], reverse=True)[:5]

        # If RBAC filtered out all documents, return a clear access-control message
        if not sorted_parents:
            msg = f"No RBAC-authorized documents matched roles {state['user_roles']} in tenant '{state['tenant_id']}'."
            return {"draft_answer": msg, "final_answer": msg, "citations": []}

        # Formats Parent sections with explicit `[DOC_ID::PARENT_ID]` citation tags
        context_blocks, citations = [], []
        for p in sorted_parents:
            cite_tag = f"[{p['parent_id']}]"
            citations.append(cite_tag)
            context_blocks.append(
                f"CITATION_ID: {cite_tag} | SECTION: {p['section_path']} | RERANK_SCORE: {p['rerank_score']}\n"
                f"{p['parent_content']}"
            )

        # If G-Eval sent this draft back for self-correction, inject the auditor's repair instructions
        prior_repair = state.get("geval_report", {}).get("repair_instructions", "")
        sys_prompt = (
            "You are the Research Gateway AI Principal Synthesizer.\n"
            "Answer using ONLY the provided CITATION_ID blocks. Cite every claim inline (e.g., [DOC-01::P0001])."
        )
        if prior_repair:
            sys_prompt += f"\n\nCRITICAL AUDITOR REPAIR INSTRUCTION:\n{prior_repair}"

        # Generates the synthesized response using the 70B reasoning model
        draft, telemetry = await self.router.ainvoke(
            system_prompt=sys_prompt,
            user_prompt="Retrieved Parent Contexts:\n\n" + "\n\n---\n\n".join(context_blocks) + f"\n\nQuestion: {state['query']}",
            task_type="complex_synthesis",
        )

        return {
            "draft_answer": draft,
            "citations": citations,
            "retry_count": state.get("retry_count", 0) + 1,
            "routing_ledger": [telemetry.model_dump()],
        }

    # NODE 7: Runs G-Eval hallucination check and writes approved answers to Redis Semantic Cache
    async def geval_gate_node(self, state: ResearchGatewayState) -> Dict[str, Any]:
        # Skips G-Eval for clarification or direct telemetry responses
        if state["route"] != "parallel_map_reduce_rag" or not state.get("citations"):
            return {
                "final_answer": state["draft_answer"],
                "geval_report": {"is_faithful": True, "faithfulness_score": 1.0, "coherence_score": 1.0},
            }

        # Collects all retrieved parent text blocks for G-Eval verification
        context_blocks = [
            f"[{c['parent_id']}] {c['parent_content']}"
            for m in state.get("mapped_rag_results", [])
            for c in m.get("retrieved_parents", [])
        ]

        # Calls the 70B G-Eval Judge
        report = await self.geval.evaluate(
            query=state["query"],
            context_blocks=context_blocks,
            candidate_answer=state["draft_answer"],
        )

        # Approves if faithful OR if we already ran 1 self-correction retry (prevents infinite loops)
        if report["is_faithful"] or state.get("retry_count", 0) >= 2:
            # Caches high-faithfulness answers in Redis scoped to the user's RBAC roles
            if report["faithfulness_score"] >= 0.75:
                await self.cache.set(
                    query=state["query"],
                    tenant_id=state["tenant_id"],
                    user_roles=state["user_roles"],
                    response_payload={
                        "final_answer": state["draft_answer"],
                        "citations": state.get("citations", []),
                        "geval_report": report,
                    },
                )
            return {"final_answer": state["draft_answer"], "geval_report": report}

        # Returns the audit report so `_route_after_geval` triggers self-correction
        return {"geval_report": report}

    # Conditional Edge 1: Fans out sub-queries in parallel using LangGraph `Send` API
    @staticmethod
    def _route_after_intent(state: ResearchGatewayState):
        route = state["route"]
        if route == "clarify":
            return "reduce_synthesizer"
        if route == "mcp_tool":
            return "mcp_tool_node"
        if route == "a2a_delegate":
            return "a2a_delegation_node"
        # Spawns parallel `map_rag_worker` tasks—one per decomposed sub-query
        return [
            Send(
                "map_rag_worker",
                {
                    "sub_query": sq,
                    "tenant_id": state["tenant_id"],
                    "user_roles": state["user_roles"],
                    "department": state.get("department"),
                },
            )
            for sq in state.get("sub_queries", [state["query"]])
        ]

    # Conditional Edge 2: Approves faithful drafts or routes unfaithful drafts back for repair
    @staticmethod
    def _route_after_geval(state: ResearchGatewayState) -> str:
        if state.get("geval_report", {}).get("is_faithful", True) or state.get("retry_count", 0) >= 2:
            return "approved"
        return "self_correct"
