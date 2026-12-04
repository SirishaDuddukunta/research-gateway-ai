# Imports `asyncio` so we can run CPU-bound embedding models in background threads without blocking FastAPI
import asyncio
# Imports `hashlib` to create deterministic SHA-256 keys for exact cache lookups & RBAC role fingerprints
import hashlib
# Imports `json` to serialize and deserialize cached response dictionaries
import json
# Imports `re` (regular expressions) to clean and normalize user query text
import re
# Imports `time` to measure exact cache-hit latency in milliseconds (<80ms SLA)
import time
# Imports `uuid` to generate unique Redis hash keys for Tier-2 vector entries
import uuid
# Imports `numpy` to convert embedding vectors into raw 32-bit float bytes required by RediSearch
import numpy as np
# Imports Python type annotations
from typing import Optional, Dict, Any, List
# Imports Redis's asynchronous client
import redis.asyncio as redis
# Imports RediSearch field definitions (TagField for RBAC filtering, VectorField for HNSW similarity)
from redis.commands.search.field import TagField, TextField, VectorField
# Imports RediSearch index configuration helpers
from redis.commands.search.index_definition import IndexDefinition, IndexType
# Imports RediSearch query builder
from redis.commands.search.query import Query
# Imports SentenceTransformer for computing query embeddings
from sentence_transformers import SentenceTransformer
# Imports our application configuration
from src.core.config import get_settings

# Loads singleton settings
settings = get_settings()


# Enterprise Two-Tier Semantic Cache with Strict Role-Based Access Control (RBAC) Isolation
class MultiTierSemanticCache:
    # Initializes the cache with an async Redis connection and our shared BGE embedding model
    def __init__(self, redis_client: redis.Redis, embedding_model: SentenceTransformer):
        # Stores the async Redis connection
        self.redis = redis_client
        # Stores the SentenceTransformer model (reused from HybridRetriever to save RAM)
        self.embedder = embedding_model
        # Name of the RediSearch HNSW index (`idx:rg_semantic_cache`)
        self.index_name = settings.SEMANTIC_CACHE_INDEX
        # Cosine similarity threshold (0.94) required to count a paraphrased question as a cache hit
        self.sim_threshold = settings.SEMANTIC_CACHE_SIMILARITY_THRESHOLD
        # Time-To-Live (24 hours) before cached entries automatically expire
        self.ttl = settings.SEMANTIC_CACHE_TTL_SECONDS

    # Creates the RediSearch HNSW Vector Index inside Redis on server startup
    async def initialize_index(self) -> None:
        try:
            # Checks if the index already exists; if it does, do nothing
            await self.redis.ft(self.index_name).info()
        except Exception:
            # Defines the schema of fields stored in every cached Redis Hash
            schema = (
                # `rbac_scope` is indexed as an exact TAG so an Intern NEVER sees an Admin's cached answer
                TagField("rbac_scope"),
                # `normalized_query` stores the cleaned question text for debugging
                TextField("normalized_query"),
                # `response_json` stores the full serialized answer, citations, and G-Eval report
                TextField("response_json"),
                # `embedding` stores a 384-dim FLOAT32 vector indexed with HNSW for <50ms similarity search
                VectorField(
                    "embedding",
                    "HNSW",
                    {
                        "TYPE": "FLOAT32",
                        "DIM": settings.DENSE_VECTOR_DIM,
                        "DISTANCE_METRIC": "COSINE",
                        "M": 16,
                        "EF_CONSTRUCTION": 200,
                    },
                ),
            )
            # Tells RediSearch to automatically index any Redis Hash whose key starts with `rg:semcache:vec:`
            definition = IndexDefinition(prefix=["rg:semcache:vec:"], index_type=IndexType.HASH)
            # Creates the index inside Redis
            await self.redis.ft(self.index_name).create_index(fields=schema, definition=definition)

    # Cleans a user query (lowercase, collapses extra spaces, strips punctuation) so minor typos still match
    @staticmethod
    def _normalize_query(query: str) -> str:
        # Converts to lowercase and replaces multiple spaces/newlines with a single space
        cleaned = re.sub(r"\s+", " ", query.strip().lower())
        # Removes punctuation except hyphens and question marks (preserving codes like `ERR-5042`)
        return re.sub(r"[^\w\s\-\?]", "", cleaned)

    # Creates a unique 24-character cryptographic fingerprint from Tenant ID + Sorted User Roles
    @staticmethod
    def _build_rbac_scope(tenant_id: str, user_roles: List[str]) -> str:
        # Sorts and deduplicates roles so `["sre", "admin"]` and `["admin", "sre"]` produce the same scope
        sorted_roles = ",".join(sorted(set(r.strip().lower() for r in user_roles)))
        # Combines tenant_id and roles into one canonical string
        raw_scope = f"{tenant_id.strip().lower()}::{sorted_roles}"
        # Hashes the scope string into a clean alphanumeric tag safe for RediSearch TAG queries
        return hashlib.sha256(raw_scope.encode("utf-8")).hexdigest()[:24]

    # Checks Tier-1 (Exact Match) and Tier-2 (Semantic Vector Match) for a cached answer
    async def get(
        self, query: str, tenant_id: str, user_roles: List[str]
    ) -> Optional[Dict[str, Any]]:
        # Starts a high-precision stopwatch to measure cache lookup latency
        start_ts = time.perf_counter()
        # Normalizes the incoming user query
        norm_query = self._normalize_query(query)
        # Computes the user's strict RBAC scope tag
        rbac_scope = self._build_rbac_scope(tenant_id, user_roles)

        # ----------------------------------------------------------------------
        # TIER 1: O(1) Exact Normalized SHA-256 Lookup (~2ms latency)
        # ----------------------------------------------------------------------
        # Hashes (RBAC scope + normalized query) into a deterministic Redis key
        exact_hash = hashlib.sha256(f"{rbac_scope}::{norm_query}".encode("utf-8")).hexdigest()
        # Queries Redis directly by key
        exact_payload = await self.redis.get(f"rg:semcache:exact:{exact_hash}")
        # If found, return immediately without running embedding or vector search!
        if exact_payload:
            # Calculates elapsed time in milliseconds
            latency_ms = round((time.perf_counter() - start_ts) * 1000, 2)
            # Parses stored JSON string back into a Python dictionary
            data = json.loads(exact_payload)
            # Attaches telemetry proving this was an L1 Exact Cache Hit
            data["cache_metadata"] = {
                "hit": True,
                "tier": "L1_EXACT_HASH",
                "similarity": 1.0,
                "latency_ms": latency_ms,
                "rbac_scope": rbac_scope,
            }
            return data

        # ----------------------------------------------------------------------
        # TIER 2: RediSearch HNSW Vector Semantic Lookup (<80ms latency)
        # ----------------------------------------------------------------------
        # Converts the normalized query into a 384-d unit vector inside a non-blocking worker thread
        vec_np = await asyncio.to_thread(
            self.embedder.encode, norm_query, normalize_embeddings=True
        )
        # Converts the NumPy float32 array into raw bytes expected by RediSearch
        query_bytes = np.asarray(vec_np, dtype=np.float32).tobytes()

        # Builds a RediSearch hybrid query: FIRST filters strictly by `@rbac_scope`, THEN finds nearest vector
        redis_query = (
            Query(f"(@rbac_scope:{{{rbac_scope}}})=>[KNN 1 @embedding $vec AS vector_distance]")
            .sort_by("vector_distance")
            .return_fields("response_json", "vector_distance", "normalized_query")
            .dialect(2)
        )

        try:
            # Executes the HNSW KNN search in Redis
            search_res = await self.redis.ft(self.index_name).search(
                redis_query, query_params={"vec": query_bytes}
            )
            # Checks if at least one matching entry exists for this RBAC role scope
            if search_res.docs:
                # Grabs the closest semantic match
                top_doc = search_res.docs[0]
                # RediSearch returns Cosine Distance (0 = identical, 2 = opposite); convert to Cosine Similarity
                cosine_similarity = 1.0 - float(top_doc.vector_distance)
                # Checks if similarity meets or exceeds our 0.94 threshold
                if cosine_similarity >= self.sim_threshold:
                    # Calculates total lookup time in milliseconds
                    latency_ms = round((time.perf_counter() - start_ts) * 1000, 2)
                    # Deserializes the cached response JSON
                    data = json.loads(top_doc.response_json)
                    # Attaches cache hit telemetry
                    data["cache_metadata"] = {
                        "hit": True,
                        "tier": "L2_SEMANTIC_HNSW",
                        "similarity": round(cosine_similarity, 4),
                        "matched_query": top_doc.normalized_query,
                        "latency_ms": latency_ms,
                        "rbac_scope": rbac_scope,
                    }
                    return data
        except Exception:
            # If Redis index is temporarily unavailable, fail open gracefully and run the live pipeline
            pass

        # Returns None on a cache miss so LangGraph runs the full multi-agent pipeline
        return None

    # Stores a verified, high-faithfulness answer into BOTH Tier-1 and Tier-2 Redis caches
    async def set(
        self,
        query: str,
        tenant_id: str,
        user_roles: List[str],
        response_payload: Dict[str, Any],
    ) -> None:
        # Normalizes the query string
        norm_query = self._normalize_query(query)
        # Computes the strict RBAC scope fingerprint
        rbac_scope = self._build_rbac_scope(tenant_id, user_roles)
        # Serializes the response dictionary into a JSON string
        serialized = json.dumps(response_payload)

        # Computes Tier-1 Exact Hash key
        exact_hash = hashlib.sha256(f"{rbac_scope}::{norm_query}".encode("utf-8")).hexdigest()
        exact_key = f"rg:semcache:exact:{exact_hash}"

        # Computes the query embedding in a background thread for Tier-2 HNSW storage
        vec_np = await asyncio.to_thread(
            self.embedder.encode, norm_query, normalize_embeddings=True
        )
        # Converts embedding to raw float32 bytes
        vec_bytes = np.asarray(vec_np, dtype=np.float32).tobytes()
        # Generates a unique Redis Hash key with the `rg:semcache:vec:` prefix indexed by RediSearch
        vec_key = f"rg:semcache:vec:{uuid.uuid4().hex}"

        # Uses a Redis pipeline to send all 3 write commands in a single network round-trip
        pipe = self.redis.pipeline(transaction=False)
        # Stores Tier-1 exact key with 24-hour TTL
        pipe.setex(exact_key, self.ttl, serialized)
        # Stores Tier-2 vector hash fields
        pipe.hset(
            vec_key,
            mapping={
                "rbac_scope": rbac_scope,
                "normalized_query": norm_query,
                "response_json": serialized,
                "embedding": vec_bytes,
            },
        )
        # Sets 24-hour TTL expiration on the Tier-2 vector hash as well
        pipe.expire(vec_key, self.ttl)
        # Executes the batched Redis pipeline
        await pipe.execute()
