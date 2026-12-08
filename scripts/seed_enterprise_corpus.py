# Imports `asyncio` to run concurrent ingestion requests cleanly
import asyncio
# Imports `httpx` to call the running FastAPI ingestion endpoint asynchronously
import httpx

# Base URL where `uvicorn main:app` is listening
BASE_URL = "http://127.0.0.1:8000"
# Tenant identifier shared across all seeded enterprise documents
TENANT_ID = "relevance_lab_prod"

# Corpus definition: (department, allowed_roles, document_count, markdown_template)
TIERS = [
    ("public_ops", ["intern", "sre", "platform_eng", "finance", "exec"], 30,
     "Enterprise Onboarding & Helpdesk Policy #{i}\n\n## Overview\nAll employees must enable MFA within 24 hours. VPN access requires IT ticket approval. Standard holiday calendar applies to all regions."),
    ("platform_engineering", ["sre", "platform_eng", "exec"], 30,
     "Qdrant & Hybrid RAG Architecture Spec #{i}\n\n## Retrieval Tuning\nService #{i} uses Qdrant HNSW (m=16, ef_construct=100) with Dense + BM25 RRF fusion and BGE Cross-Encoder reranking. Target p95 latency is under 450ms."),
    ("finance_ops", ["finance", "exec"], 25,
     "Quarterly Cloud & LLM FinOps Report #{i}\n\n## Spend Breakdown\nQ{q} token spend was reduced by 35% via Redis semantic caching (<80ms hit latency) and 8B/70B model routing. Vendor contract #{i} renews in Q4."),
    ("executive_confidential", ["exec"], 15,
     "CONFIDENTIAL Board & Compensation Memo #{i}\n\n## Executive Banding\nProject Helios M&A valuation is $420M. VP-level equity refresh band #{i} is strictly restricted to executive leadership."),
]


# Builds 100 synthetic RBAC-tagged Markdown documents and ingests them concurrently
async def seed_all():
    # Limits simultaneous ingestion calls to 10 so local Qdrant/Postgres pools stay healthy
    sem = asyncio.Semaphore(10)
    # Accumulates the JSON payloads for all documents across every department tier
    docs = []
    for dept, roles, count, template in TIERS:
        for i in range(1, count + 1):
            docs.append({
                "doc_id": f"{dept.upper()}-{i:03d}",
                "tenant_id": TENANT_ID,
                "department": dept,
                "allowed_roles": roles,
                "markdown_content": f"# {dept.replace('_', ' ').title()} Doc {i}\n\n" + template.format(i=i, q=(i % 4) + 1),
            })

    # Reuses a single HTTP connection pool across all ingestion requests
    async with httpx.AsyncClient(timeout=60.0) as client:
        # Sends one document ingestion request under the concurrency semaphore
        async def ingest_one(payload):
            async with sem:
                r = await client.post(f"{BASE_URL}/v1/documents/ingest", json=payload)
                r.raise_for_status()
                return payload["doc_id"]

        # Dispatches all ingestion tasks concurrently and collects any exceptions without aborting early
        results = await asyncio.gather(*(ingest_one(d) for d in docs), return_exceptions=True)
        # Separates failed requests from successful ones for summary reporting
        errors = [r for r in results if isinstance(r, Exception)]
        ok = len(results) - len(errors)
        print(f"Seeded {ok}/{len(docs)} documents cleanly (failed: {len(errors)}).")
        if errors:
            print(f"Sample error: {type(errors[0]).__name__}: {errors[0]}")


if __name__ == "__main__":
    # Runs the async corpus seeder from the CLI
    asyncio.run(seed_all())
