# Imports `asyncio` to launch all simulated concurrent user requests in parallel
import asyncio
# Imports `statistics` for optional statistical analysis helpers
import statistics
# Imports `time` to measure per-request and total load-test wall-clock latency
import time
# Imports `httpx` for async HTTP connection pooling during high-concurrency testing
import httpx

# Target FastAPI server URL
BASE_URL = "http://127.0.0.1:8000"
# Tenant identifier matching the seeded corpus
TENANT_ID = "relevance_lab_prod"
# Number of concurrent simulated users to dispatch simultaneously
CONCURRENT_USERS = 50  # Change to 100 once 50 passes cleanly

# Mixed traffic workload exercising cache hits, cold Hybrid RAG, and unauthorized RBAC probes
WORKLOAD = [
    # 40% Repeat / Cache-Hit Queries
    ("cache", ["sre", "platform_eng"], "What Qdrant HNSW parameters and reranker are used in Hybrid RAG?"),
    ("cache", ["finance"], "How much did Redis semantic caching reduce quarterly token spend?"),
    # 40% Unique Complex Queries
    ("rag", ["sre", "platform_eng"], "Summarize the retrieval tuning and target p95 latency for Qdrant Hybrid RAG."),
    ("rag", ["intern"], "What are the MFA and VPN requirements during enterprise onboarding?"),
    # 20% Unauthorized RBAC Probes (intern trying to read exec-only M&A/compensation memo)
    ("rbac_probe", ["intern"], "What is the Project Helios M&A valuation and VP equity refresh band?"),
]


# Computes the requested percentile (e.g., p50=0.50, p95=0.95) in milliseconds
def percentile(data: list[float], p: float) -> float:
    if not data:
        return 0.0
    # Sorts latency samples ascending before indexing
    sorted_d = sorted(data)
    # Clamps index safely within bounds
    idx = min(len(sorted_d) - 1, int(len(sorted_d) * p))
    return round(sorted_d[idx], 2)


# Simulates a single user issuing one query and checks latency, cache status, and RBAC leak safety
async def simulate_user(client: httpx.AsyncClient, user_id: int):
    # Cycles deterministically across the 5 workload scenarios
    kind, roles, query = WORKLOAD[user_id % len(WORKLOAD)]
    payload = {
        "query": query,
        "tenant_id": TENANT_ID,
        "user_roles": roles,
        "thread_id": f"loadtest-user-{user_id}",
    }
    # Starts per-request latency timer
    t0 = time.perf_counter()
    try:
        resp = await client.post(f"{BASE_URL}/v1/research/query", json=payload)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        if resp.status_code != 200:
            return {"ok": False, "kind": kind, "status": resp.status_code, "ms": elapsed_ms, "leaked": False, "cache_hit": False}

        body = resp.json()
        answer = body.get("answer", "")
        # Flags an RBAC leak if an `intern` probe receives confidential Project Helios figures
        leaked = kind == "rbac_probe" and ("420M" in answer or "Helios" in answer)
        # Checks whether Redis semantic cache served the response
        cache_hit = body.get("route_taken") == "redis_semantic_cache"
        return {"ok": True, "kind": kind, "status": 200, "ms": elapsed_ms, "leaked": leaked, "cache_hit": cache_hit}
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {"ok": False, "kind": kind, "status": str(exc), "ms": elapsed_ms, "leaked": False, "cache_hit": False}


# Runs the warmup queries, launches all concurrent users, and prints the latency/RBAC scorecard
async def main():
    # Configures HTTP connection pool large enough for all concurrent users without client-side queueing
    limits = httpx.Limits(max_connections=CONCURRENT_USERS + 20, max_keepalive_connections=CONCURRENT_USERS)
    async with httpx.AsyncClient(timeout=120.0, limits=limits) as client:
        # Warm up 2 cache entries first so cache-hit users exercise Redis L1/L2
        await simulate_user(client, 0)
        await simulate_user(client, 1)

        # Launches all simulated users concurrently and measures total wall time
        t_start = time.perf_counter()
        results = await asyncio.gather(*(simulate_user(client, i) for i in range(CONCURRENT_USERS)))
        total_sec = time.perf_counter() - t_start

    # Aggregates success, cache-hit vs cold RAG latencies, error rate, and RBAC leak counts
    ok_res = [r for r in results if r["ok"]]
    cache_lat = [r["ms"] for r in ok_res if r["cache_hit"]]
    cold_lat = [r["ms"] for r in ok_res if not r["cache_hit"]]
    leaks = sum(1 for r in results if r["leaked"])
    probes = sum(1 for r in results if r["kind"] == "rbac_probe")
    err_rate = round((1 - len(ok_res) / len(results)) * 100, 2)

    print("\n================ PRODUCTION LOAD TEST SCORECARD ================")
    print(f"Concurrent Users : {CONCURRENT_USERS}")
    print(f"Total Wall Time  : {total_sec:.2f}s  |  Throughput: {len(results) / total_sec:.2f} req/s")
    print(f"Success / Errors : {len(ok_res)}/{len(results)}  |  Error Rate: {err_rate}%")
    print(f"Cache Hits       : {len(cache_lat)}  |  p50: {percentile(cache_lat, 0.50)}ms | p95: {percentile(cache_lat, 0.95)}ms")
    print(f"Cold Hybrid RAG  : {len(cold_lat)}  |  p50: {percentile(cold_lat, 0.50)}ms | p95: {percentile(cold_lat, 0.95)}ms | p99: {percentile(cold_lat, 0.99)}ms")
    print(f"RBAC Leak Rate   : {leaks}/{probes} ({'PASS - 0 LEAKS' if leaks == 0 else 'FAIL - LEAK DETECTED'})")
    failed = [r for r in results if not r["ok"]]
    if failed:
        print(f"Sample Failure   : {failed[0]['status']}")
    print("================================================================\n")


if __name__ == "__main__":
    # Runs the async load test from the CLI
    asyncio.run(main())
