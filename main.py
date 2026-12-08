# Imports `json`, `time`, and `uuid` for SSE streaming payloads, latency metrics, and thread IDs
import json
import time
import uuid
# Imports `sys` and `asyncio` so we can enforce Windows SelectorEventLoop before Uvicorn starts its event loop
import sys
import asyncio

if sys.platform == "win32":
    # Psycopg3 async pools cannot run on Windows' default ProactorEventLoop, so enforce SelectorEventLoop policy
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    try:
        # Uvicorn imports `main:app` during `config.load_app()` before `server.run()` calls `get_loop_factory()`.
        # Overriding `asyncio_loop_factory` here ensures `uvicorn main:app` uses SelectorEventLoop without needing `--loop`.
        import uvicorn.loops.asyncio as _uvicorn_asyncio_loop

        def _windows_selector_loop_factory(use_subprocess: bool = False):
            # Always return SelectorEventLoop on Windows regardless of reload/subprocess mode
            return asyncio.SelectorEventLoop

        _uvicorn_asyncio_loop.asyncio_loop_factory = _windows_selector_loop_factory
    except ImportError:
        # Ignore if Uvicorn is not installed (e.g., when importing schemas in lightweight scripts)
        pass
# Imports `asynccontextmanager` to cleanly open/close database connection pools on server startup/shutdown
from contextlib import asynccontextmanager
# Imports type annotations
from typing import List, Optional, Dict, Any
# Imports `httpx` and `redis.asyncio`
import httpx
import redis.asyncio as redis
# Imports FastAPI web framework classes
from fastapi import FastAPI, HTTPException, Header, Query
from fastapi.responses import StreamingResponse
# Imports PostgreSQL async connection pool and LangGraph checkpointer
from psycopg_pool import AsyncConnectionPool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
# Imports Pydantic BaseModel and Field for API request/response validation
from pydantic import BaseModel, Field

# Imports all our core and Research Gateway modules
from src.core.config import get_settings
from src.core.observability import tracer
from src.core.semantic_cache import MultiTierSemanticCache
from src.core.model_router import TokenAwareModelRouter
from src.research_gateway.hybrid_retriever import EnterpriseHybridRetriever
from src.research_gateway.mcp_agent import EnterpriseMCPToolAgent, SecurityGuardrailViolation
from src.research_gateway.a2a_protocol import A2AProtocolCoordinator, JSONRPCRequest
from src.research_gateway.orchestrator_graph import ResearchGatewayOrchestrator
from evals.geval_judge import GEvalJudge

# Loads singleton settings
settings = get_settings()


# Request schema for `POST /v1/documents/ingest`
class DocumentIngestRequest(BaseModel):
    doc_id: str = Field(..., examples=["SOP-QDRANT-009"])
    tenant_id: str = Field(default="relevance_lab_prod")
    department: str = Field(default="platform_engineering")
    allowed_roles: List[str] = Field(default=["sre", "platform_eng", "admin"])
    markdown_content: str


# Request schema for `POST /v1/research/query`
class ResearchQueryRequest(BaseModel):
    query: str
    tenant_id: str = Field(default="relevance_lab_prod")
    user_roles: List[str] = Field(default=["sre", "platform_eng"])
    department: Optional[str] = Field(default=None)
    thread_id: Optional[str] = Field(default=None)


# Response schema returned by `POST /v1/research/query`
class ResearchQueryResponse(BaseModel):
    thread_id: str
    route_taken: str
    answer: str
    citations: List[str]
    cache_metadata: Dict[str, Any]
    geval_faithfulness_score: Optional[float]
    geval_coherence_score: Optional[float]
    routing_ledger: List[Dict[str, Any]]
    total_latency_ms: float


# Dependency container holding shared connection pools and initialized AI engines
class AppContainer:
    pg_pool: AsyncConnectionPool
    redis_client: redis.Redis
    http_client: httpx.AsyncClient
    router: TokenAwareModelRouter
    cache: MultiTierSemanticCache
    retriever: EnterpriseHybridRetriever
    mcp_agent: EnterpriseMCPToolAgent
    a2a: A2AProtocolCoordinator
    orchestrator: ResearchGatewayOrchestrator


# Instantiates the global container
container = AppContainer()


# FastAPI Lifespan: initializes pools & models once on boot, and closes connections cleanly on shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Opens the async PostgreSQL connection pool (5 to 25 connections)
    container.pg_pool = AsyncConnectionPool(
        conninfo=settings.POSTGRES_DSN,
        min_size=settings.PG_POOL_MIN_SIZE,
        max_size=settings.PG_POOL_MAX_SIZE,
        kwargs={"autocommit": True},
        open=False,
    )
    await container.pg_pool.open()

    # Creates LangGraph's checkpoint tables inside PostgreSQL if they don't exist yet
    checkpointer = AsyncPostgresSaver(container.pg_pool)
    await checkpointer.setup()

    # Connects to Redis Stack and creates an async HTTP client for A2A calls
    container.redis_client = redis.from_url(settings.REDIS_URL, decode_responses=False)
    container.http_client = httpx.AsyncClient()

    # Initializes the Token-Aware Router and Hybrid Retriever (Qdrant + Postgres + BGE models)
    container.router = TokenAwareModelRouter()
    container.retriever = EnterpriseHybridRetriever(pg_pool=container.pg_pool)
    await container.retriever.initialize_storage()

    # Initializes the 2-Tier Redis Semantic Cache and builds its RediSearch HNSW vector index
    container.cache = MultiTierSemanticCache(
        redis_client=container.redis_client,
        embedding_model=container.retriever.dense_model,
    )
    await container.cache.initialize_index()

    # Initializes MCP tools, A2A coordinator, G-Eval Judge, and the compiled LangGraph orchestrator
    container.mcp_agent = EnterpriseMCPToolAgent()
    container.a2a = A2AProtocolCoordinator(http_client=container.http_client)
    geval_judge = GEvalJudge(router=container.router)

    container.orchestrator = ResearchGatewayOrchestrator(
        router=container.router,
        cache=container.cache,
        retriever=container.retriever,
        mcp_agent=container.mcp_agent,
        a2a_coordinator=container.a2a,
        geval_judge=geval_judge,
        checkpointer=checkpointer,
    )
    # Yields control so FastAPI starts serving incoming HTTP requests
    yield
    # Gracefully closes all open connections when the server stops
    await container.http_client.aclose()
    await container.redis_client.aclose()
    await container.pg_pool.close()


# Creates the main FastAPI application instance
app = FastAPI(title=settings.APP_NAME, version=settings.APP_VERSION, lifespan=lifespan)


# Health check endpoint used by Docker/Kubernetes load balancers
@app.get("/healthz", tags=["System"])
async def healthcheck():
    return {"status": "ok", "service": settings.APP_NAME, "version": settings.APP_VERSION}


# Endpoint to ingest Markdown documents with Parent-Child splitting & RBAC permissions
@app.post("/v1/documents/ingest", tags=["Hybrid RAG Ingestion"])
async def ingest_document(req: DocumentIngestRequest):
    stats = await container.retriever.ingest_markdown_document(
        doc_id=req.doc_id,
        tenant_id=req.tenant_id,
        department=req.department,
        allowed_roles=req.allowed_roles,
        markdown_text=req.markdown_content,
    )
    return {"status": "INDEXED", **stats}


# Main synchronous-response REST endpoint running the full multi-agent LangGraph workflow
@app.post("/v1/research/query", response_model=ResearchQueryResponse, tags=["Multi-Agent Orchestration"])
async def execute_research_query(req: ResearchQueryRequest):
    # Starts end-to-end request timer
    start_ts = time.perf_counter()
    # Generates a unique thread ID if the caller didn't supply an existing conversation thread
    thread_id = req.thread_id or f"thread-{uuid.uuid4().hex[:12]}"
    # Configures LangGraph to save state checkpoints under this `thread_id` in PostgreSQL
    config = {"configurable": {"thread_id": thread_id}}

    # Wraps execution inside Langfuse trajectory tracing
    with tracer.trace_request(thread_id, req.user_roles, req.tenant_id, req.query):
        try:
            # Runs the compiled LangGraph state machine asynchronously
            final_state = await container.orchestrator.graph.ainvoke(
                {
                    "query": req.query,
                    "tenant_id": req.tenant_id,
                    "user_roles": req.user_roles,
                    "department": req.department,
                    "mapped_rag_results": [],
                    "routing_ledger": [],
                },
                config=config,
            )
        except SecurityGuardrailViolation as exc:
            # Returns HTTP 400 Bad Request if prompt injection was detected
            raise HTTPException(status_code=400, detail=str(exc))

    # Computes total wall-clock latency in milliseconds
    total_latency_ms = round((time.perf_counter() - start_ts) * 1000, 2)
    # Extracts G-Eval quality scores if the judge ran (skipped on cache hits)
    geval_rep = final_state.get("geval_report", {})
    # Reports `redis_semantic_cache` when served from cache, otherwise the graph route taken
    route_taken = "redis_semantic_cache" if final_state.get("cache_hit") else final_state.get("route", "unknown")

    # Emits a structured JSON audit log event
    tracer.emit_audit_event(
        "query_completed",
        thread_id,
        {"route": route_taken, "latency_ms": total_latency_ms, "cache_hit": final_state.get("cache_hit", False)},
    )

    return ResearchQueryResponse(
        thread_id=thread_id,
        route_taken=route_taken,
        answer=final_state.get("final_answer", ""),
        citations=final_state.get("citations", []),
        cache_metadata=final_state.get("cache_metadata", {}),
        geval_faithfulness_score=geval_rep.get("faithfulness_score"),
        geval_coherence_score=geval_rep.get("coherence_score"),
        routing_ledger=final_state.get("routing_ledger", []),
        total_latency_ms=total_latency_ms,
    )


# Server-Sent Events (SSE) streaming endpoint for real-time UI progress & token streaming
@app.get("/v1/research/stream", tags=["Multi-Agent Orchestration"])
async def stream_research_query(
    query: str = Query(...),
    tenant_id: str = Query(default="relevance_lab_prod"),
    user_roles: str = Query(default="sre,platform_eng"),
    thread_id: Optional[str] = Query(default=None),
):
    resolved_thread = thread_id or f"stream-{uuid.uuid4().hex[:10]}"
    roles_list = [r.strip() for r in user_roles.split(",") if r.strip()]
    config = {"configurable": {"thread_id": resolved_thread}}

    async def event_generator():
        async for event in container.orchestrator.graph.astream_events(
            {
                "query": query,
                "tenant_id": tenant_id,
                "user_roles": roles_list,
                "department": None,
                "mapped_rag_results": [],
                "routing_ledger": [],
            },
            config=config,
            version="v2",
        ):
            kind = event["event"]
            if kind == "on_chain_start" and event["name"] in {
                "security_and_cache_gate",
                "intent_clarifier",
                "map_rag_worker",
                "mcp_tool_node",
                "a2a_delegation_node",
                "reduce_synthesizer",
                "geval_gate",
            }:
                yield f"event: node_transition\ndata: {json.dumps({'node': event['name'], 'status': 'STARTED'})}\n\n"
            elif kind == "on_chat_model_stream":
                chunk = event["data"]["chunk"].content
                if chunk:
                    yield f"event: token\ndata: {json.dumps({'token': chunk})}\n\n"
        yield f"event: complete\ndata: {json.dumps({'thread_id': resolved_thread})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# Inspects saved PostgreSQL checkpoints for any `thread_id` (Time-Travel Debugging & Audit Lineage)
@app.get("/v1/research/threads/{thread_id}/history", tags=["PostgreSQL State Checkpointing"])
async def get_thread_checkpoint_history(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    history = []
    async for snap in container.orchestrator.graph.aget_state_history(config):
        history.append(
            {
                "checkpoint_id": snap.config["configurable"].get("checkpoint_id"),
                "next_nodes": snap.next,
                "route": snap.values.get("route"),
                "retry_count": snap.values.get("retry_count", 0),
                "created_at": snap.created_at,
            }
        )
    return {"thread_id": thread_id, "checkpoints": history}


# Publishes the Google A2A Agent Card so peer agents can discover Research Gateway AI
@app.get("/.well-known/agent.json", tags=["Agent2Agent (A2A) Protocol"])
async def get_a2a_agent_card():
    return container.a2a.agent_card.model_dump()


# Inbound Agent2Agent (A2A) JSON-RPC 2.0 endpoint accepting `tasks/send` requests from peer agents
@app.post("/a2a/rpc", tags=["Agent2Agent (A2A) Protocol"])
async def handle_a2a_jsonrpc(rpc_req: JSONRPCRequest, x_a2a_signature: Optional[str] = Header(default=None)):
    if rpc_req.method != "tasks/send":
        return {"jsonrpc": "2.0", "id": rpc_req.id, "error": {"code": -32601, "message": "Method not found"}}

    params = rpc_req.params
    parts = params.get("message", {}).get("parts", [])
    query_text = " ".join(p.get("text", "") for p in parts if p.get("type") == "text")
    meta = params.get("metadata", {})
    config = {"configurable": {"thread_id": params.get("id", f"a2a-{uuid.uuid4().hex[:8]}")}}

    state_out = await container.orchestrator.graph.ainvoke(
        {
            "query": query_text,
            "tenant_id": meta.get("tenant_id", "relevance_lab_prod"),
            "user_roles": meta.get("user_roles", ["sre"]),
            "department": None,
            "mapped_rag_results": [],
            "routing_ledger": [],
        },
        config=config,
    )

    return {
        "jsonrpc": "2.0",
        "id": rpc_req.id,
        "result": {
            "id": params.get("id"),
            "status": {"state": "completed"},
            "artifacts": [
                {
                    "name": "research_gateway_response",
                    "parts": [{"type": "text", "text": state_out.get("final_answer", "")}],
                    "metadata": {"citations": state_out.get("citations", [])},
                }
            ],
        },
    }


# Returns live cumulative USD savings from Token-Aware Model Routing (8B vs 70B)
@app.get("/v1/telemetry/cost-savings", tags=["LLMOps Telemetry"])
async def get_llmops_cost_telemetry():
    return container.router.get_cost_savings_summary()
