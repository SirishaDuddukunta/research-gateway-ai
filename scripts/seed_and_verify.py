# Imports `asyncio` to run asynchronous HTTP calls
import asyncio
# Imports `httpx` to call our running FastAPI server
import httpx

# Base URL where `uvicorn main:app` is listening
BASE_URL = "http://localhost:8000"

# Two sample enterprise Markdown documents with different RBAC role permissions
SAMPLE_DOCS = [
    {
        "doc_id": "SOP-QDRANT-009",
        "tenant_id": "relevance_lab_prod",
        "department": "platform_engineering",
        # Only SREs, Platform Engineers, and Admins can read this runbook
        "allowed_roles": ["sre", "platform_eng", "admin"],
        "markdown_content": """# Qdrant HNSW Memory & Bulk Re-Indexing Runbook
## Error Code ERR-5042: Segment mmap Thrashing
When bulk upserting >50,000 vectors with `on_disk_payload=false`, RSS memory spikes cause OOM kills.
### Mitigation Procedure
1. Set `indexing_threshold=50000` during bulk ingestion windows.
2. Enable `on_disk=true` for HNSW graph edges and scalar int8 quantization (`always_ram=true`).
3. Verify cluster green status via MCP telemetry before re-enabling real-time writes.""",
    },
    {
        "doc_id": "SEC-COMP-2026",
        "tenant_id": "relevance_lab_prod",
        "department": "executive_compensation",
        # Strictly restricted to VP of HR and CEO (Interns and SREs must NEVER see this!)
        "allowed_roles": ["vp_hr", "ceo"],
        "markdown_content": """# FY2026 Executive Bonus Pool
## Confidential Compensation Bands
VP-level annual equity refreshers are capped at 18% of base salary pending board sign-off.""",
    },
]


# End-to-end verification workflow testing all 3 resume bullets on your live server
async def main():
    # Opens a reusable async HTTP client with a 60-second timeout
    async with httpx.AsyncClient(timeout=60.0) as client:
        # ----------------------------------------------------------------------
        # TEST 1: Ingest Enterprise Documents (Parent-Child + Qdrant + Postgres)
        # ----------------------------------------------------------------------
        print("1. Ingesting enterprise markdown documents...")
        for doc in SAMPLE_DOCS:
            r = await client.post(f"{BASE_URL}/v1/documents/ingest", json=doc)
            print("  ->", r.json())

        # ----------------------------------------------------------------------
        # TEST 2: Cold Query (Hybrid RAG + BGE Reranker + G-Eval Judge)
        # ----------------------------------------------------------------------
        print("\n2. Querying as SRE (Cold Run - Parallel Map-Reduce Hybrid RAG + G-Eval)...")
        q1 = {
            "query": "How do I mitigate ERR-5042 segment thrashing in Qdrant during bulk indexing?",
            "tenant_id": "relevance_lab_prod",
            "user_roles": ["sre"],
        }
        res1 = (await client.post(f"{BASE_URL}/v1/research/query", json=q1)).json()
        print(f"  -> Route: {res1['route_taken']} | Latency: {res1['total_latency_ms']}ms | Faithfulness: {res1['geval_faithfulness_score']}")
        print(f"  -> Citations: {res1['citations']}")
        print(f"  -> Answer Preview: {res1['answer'][:180]}...")

        # ----------------------------------------------------------------------
        # TEST 3: Warm Paraphrased Query (Redis Tier-2 HNSW Semantic Cache <80ms)
        # ----------------------------------------------------------------------
        print("\n3. Querying semantically similar phrasing as SRE (Warm Run - Redis L2 Semantic Cache)...")
        q2 = {
            "query": "Steps to fix Qdrant error ERR-5042 memory spikes when re-indexing bulk vectors?",
            "tenant_id": "relevance_lab_prod",
            "user_roles": ["sre"],
        }
        res2 = (await client.post(f"{BASE_URL}/v1/research/query", json=q2)).json()
        print(f"  -> Route: {res2['route_taken']} | Cache Meta: {res2['cache_metadata']}")

        # ----------------------------------------------------------------------
        # TEST 4: Pre-Retrieval RBAC Security Isolation (Intern Blocked!)
        # ----------------------------------------------------------------------
        print("\n4. Testing Pre-Retrieval RBAC Isolation (Intern querying Executive Compensation)...")
        q3 = {
            "query": "What is the FY2026 VP annual equity refresher cap?",
            "tenant_id": "relevance_lab_prod",
            "user_roles": ["intern"],
        }
        res3 = (await client.post(f"{BASE_URL}/v1/research/query", json=q3)).json()
        print(f"  -> Intern Response: {res3['answer']}")

        # ----------------------------------------------------------------------
        # TEST 5: PostgreSQL State Checkpointing Time-Travel Inspection
        # ----------------------------------------------------------------------
        print("\n5. Inspecting PostgreSQL State Checkpoints for Cold Run Thread...")
        hist = (await client.get(f"{BASE_URL}/v1/research/threads/{res1['thread_id']}/history")).json()
        print(f"  -> Saved Checkpoints Count: {len(hist['checkpoints'])}")

        # ----------------------------------------------------------------------
        # TEST 6: Token-Aware Model Router Cost Savings Summary
        # ----------------------------------------------------------------------
        print("\n6. Checking LLMOps Token-Aware Model Routing Cost Savings...")
        savings = (await client.get(f"{BASE_URL}/v1/telemetry/cost-savings")).json()
        print(f"  -> Cost Savings Telemetry: {savings}")


# Entry point when running `python scripts/seed_and_verify.py`
if __name__ == "__main__":
    asyncio.run(main())
