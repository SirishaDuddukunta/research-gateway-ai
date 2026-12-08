# Imports `asyncio` to run CPU-heavy embedding & reranking models in background threads
import asyncio
from src.core.concurrency import run_cpu_bound
# Imports `math` for the sigmoid function that turns Cross-Encoder logits into [0, 1] probabilities
import math
# Imports `uuid` to generate deterministic UUIDv5 point IDs (preventing duplicates on re-ingestion)
import uuid
# Imports type annotations
from typing import List, Dict, Any, Optional
# Imports PostgreSQL's asynchronous connection pool
from psycopg_pool import AsyncConnectionPool
# Imports Qdrant's asynchronous client and vector/filter models
from qdrant_client import AsyncQdrantClient, models
# Imports Markdown-aware and recursive character splitters for Parent-Child chunking
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
# Imports Bi-Encoder (Dense) and Cross-Encoder (Reranker) models
from sentence_transformers import SentenceTransformer, CrossEncoder
# Imports FastEmbed's local BM25 sparse vector generator
from fastembed import SparseTextEmbedding
# Imports application settings
from src.core.config import get_settings

# Loads singleton settings
settings = get_settings()


# Enterprise Hybrid RAG Engine (Parent-Child + Qdrant Dense/BM25 RRF + Pre-Retrieval RBAC + BGE Reranker)
class EnterpriseHybridRetriever:
    # Initializes Qdrant client, PostgreSQL pool, and loads Dense, Sparse BM25, and Cross-Encoder models
    def __init__(self, pg_pool: AsyncConnectionPool):
        # Connects to Qdrant asynchronously over HTTP REST (reliable across Docker/WSL/macOS)
        self.qdrant = AsyncQdrantClient(url=settings.QDRANT_URL, prefer_grpc=False)
        # Stores the shared PostgreSQL connection pool for Parent Document storage
        self.pg_pool = pg_pool
        # Stores the target Qdrant collection name
        self.collection_name = settings.QDRANT_COLLECTION

        # Loads the Bi-Encoder dense embedding model (`BAAI/bge-small-en-v1.5`, 384 dimensions)
        self.dense_model = SentenceTransformer(settings.DENSE_EMBEDDING_MODEL)
        # Loads the Sparse BM25 keyword embedding model (`Qdrant/bm25`)
        self.sparse_model = SparseTextEmbedding(model_name=settings.SPARSE_BM25_MODEL)
        # Loads the Cross-Encoder reranker (`BAAI/bge-reranker-base`) with 512-token context window
        self.reranker = CrossEncoder(settings.CROSS_ENCODER_MODEL, max_length=512)
        # Semaphore caps concurrent reranking jobs to 4 to protect CPU/GPU memory under traffic spikes
        self.rerank_semaphore = asyncio.Semaphore(settings.RERANK_CONCURRENCY_LIMIT)

    # Creates the PostgreSQL Parent table and Qdrant Hybrid Collection + Payload Indexes on startup
    async def initialize_storage(self) -> None:
        # Opens a connection from the PostgreSQL pool
        async with self.pg_pool.connection() as conn:
            async with conn.cursor() as cur:
                # Creates `parent_document_chunks` to store full Markdown sections outside Qdrant RAM
                await cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS parent_document_chunks (
                        parent_id TEXT PRIMARY KEY,
                        doc_id TEXT NOT NULL,
                        tenant_id TEXT NOT NULL,
                        department TEXT NOT NULL,
                        section_path TEXT NOT NULL,
                        parent_markdown TEXT NOT NULL,
                        allowed_roles TEXT[] NOT NULL,
                        created_at TIMESTAMPTZ DEFAULT NOW()
                    );
                    CREATE INDEX IF NOT EXISTS idx_parent_doc_tenant ON parent_document_chunks(tenant_id, doc_id);
                    """
                )
            # Commits the table creation transaction
            await conn.commit()

        # Checks if our Qdrant hybrid collection already exists
        exists = await self.qdrant.collection_exists(self.collection_name)
        if not exists:
            # Creates the Qdrant collection with BOTH named `dense` vectors and named `bm25` sparse vectors
            await self.qdrant.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=settings.DENSE_VECTOR_DIM,
                        distance=models.Distance.COSINE,
                        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=200),
                    )
                },
                sparse_vectors_config={
                    # Modifier.IDF applies Inverse Document Frequency weighting so rare error codes rank higher
                    "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
            # Creates inverted payload indexes on RBAC fields so Qdrant pre-filters in O(1) time
            for field in ["tenant_id", "allowed_roles", "department", "doc_id"]:
                await self.qdrant.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )

    # Ingests a Markdown document using Parent-Child splitting + Dual Dense/BM25 indexing
    async def ingest_markdown_document(
        self,
        doc_id: str,
        tenant_id: str,
        department: str,
        allowed_roles: List[str],
        markdown_text: str,
    ) -> Dict[str, Any]:
        # Step 1: Split the document by Markdown headers (`#`, `##`, `###`) into full Parent sections
        headers_to_split_on = [("#", "h1"), ("##", "h2"), ("###", "h3")]
        md_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on, strip_headers=False
        )
        parent_sections = md_splitter.split_text(markdown_text)

        # Step 2: Configure a Child splitter (380 chars with 60-char overlap) for surgical vector matching
        child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=380, chunk_overlap=60, separators=["\n\n", "\n", ". ", " "]
        )

        # Lists to collect PostgreSQL rows and Qdrant child chunk records
        parent_rows = []
        child_records = []

        # Loops through each Parent section
        for p_idx, parent_doc in enumerate(parent_sections):
            # Builds a clean, deterministic Parent ID like `SOP-QDRANT-009::P0000`
            parent_id = f"{doc_id}::P{p_idx:04d}"
            # Builds breadcrumb header path like `Runbook > Error Code ERR-5042 > Mitigation`
            header_chain = " > ".join(
                [parent_doc.metadata.get(k, "") for k in ("h1", "h2", "h3") if parent_doc.metadata.get(k)]
            ) or "Root Section"

            # Queues this Parent section for PostgreSQL insertion
            parent_rows.append(
                (
                    parent_id,
                    doc_id,
                    tenant_id,
                    department,
                    header_chain,
                    parent_doc.page_content,
                    allowed_roles,
                )
            )

            # Splits the Parent section into small Child chunks
            child_texts = child_splitter.split_text(parent_doc.page_content)
            for c_idx, child_raw in enumerate(child_texts):
                # Prepends document ID & section headers to every Child chunk (Contextual Enrichment)
                enriched_child = f"[{doc_id} | {header_chain}]\n{child_raw}"
                # Generates a deterministic UUIDv5 so re-ingesting the same doc updates in-place without duplicates
                deterministic_point_id = str(
                    uuid.uuid5(uuid.NAMESPACE_DNS, f"{tenant_id}:{parent_id}:C{c_idx:04d}")
                )
                child_records.append(
                    {
                        "point_id": deterministic_point_id,
                        "parent_id": parent_id,
                        "doc_id": doc_id,
                        "section_path": header_chain,
                        "enriched_text": enriched_child,
                    }
                )

        # If document was empty, return zero counts
        if not child_records:
            return {"doc_id": doc_id, "parents_stored": 0, "children_indexed": 0}

        # Step 3: Upsert all full Parent sections into PostgreSQL
        async with self.pg_pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.executemany(
                    """
                    INSERT INTO parent_document_chunks
                        (parent_id, doc_id, tenant_id, department, section_path, parent_markdown, allowed_roles)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (parent_id) DO UPDATE SET
                        parent_markdown = EXCLUDED.parent_markdown,
                        allowed_roles = EXCLUDED.allowed_roles;
                    """,
                    parent_rows,
                )
            await conn.commit()

        # Step 4: Compute Dense vectors and Sparse BM25 vectors for all Child chunks in background threads
        texts_to_embed = [c["enriched_text"] for c in child_records]
        dense_vecs = await asyncio.to_thread(
            self.dense_model.encode, texts_to_embed, normalize_embeddings=True
        )
        sparse_vecs = await asyncio.to_thread(
            lambda t: list(self.sparse_model.embed(t)), texts_to_embed
        )

        # Step 5: Assemble Qdrant points containing BOTH vectors and RBAC metadata
        points: List[models.PointStruct] = []
        for rec, d_vec, s_vec in zip(child_records, dense_vecs, sparse_vecs):
            points.append(
                models.PointStruct(
                    id=rec["point_id"],
                    vector={
                        "dense": d_vec.tolist(),
                        "bm25": models.SparseVector(
                            indices=s_vec.indices.tolist(),
                            values=s_vec.values.tolist(),
                        ),
                    },
                    payload={
                        "doc_id": rec["doc_id"],
                        "parent_id": rec["parent_id"],
                        "tenant_id": tenant_id,
                        "department": department,
                        "allowed_roles": allowed_roles,
                        "section_path": rec["section_path"],
                        "child_snippet": rec["enriched_text"],
                    },
                )
            )

        # Upserts all points into Qdrant asynchronously
        await self.qdrant.upsert(collection_name=self.collection_name, points=points)
        return {
            "doc_id": doc_id,
            "parents_stored": len(parent_rows),
            "children_indexed": len(points),
        }

    # Retrieves & reranks top parent documents using Pre-Retrieval RBAC + Hybrid RRF + Cross-Encoder
    async def retrieve_and_rerank(
        self,
        query: str,
        tenant_id: str,
        user_roles: List[str],
        department: Optional[str] = None,
        top_k_prefetch: int = 24,
        top_k_final: int = 5,
    ) -> List[Dict[str, Any]]:
        # Builds the mandatory Pre-Retrieval RBAC filter (enforced BEFORE vector similarity runs!)
        must_conditions = [
            models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
            models.FieldCondition(key="allowed_roles", match=models.MatchAny(any=user_roles)),
        ]
        # Adds optional department filter if provided
        if department:
            must_conditions.append(
                models.FieldCondition(key="department", match=models.MatchValue(value=department))
            )
        rbac_filter = models.Filter(must=must_conditions)

        # Encodes the user's search query into BOTH Dense and Sparse BM25 vectors concurrently
        dense_q, sparse_q = await asyncio.gather(
            asyncio.to_thread(self.dense_model.encode, query, normalize_embeddings=True),
            asyncio.to_thread(lambda q: list(self.sparse_model.embed([q]))[0], query),
        )

        # Executes Qdrant Hybrid Search: prefetches Top-24 Dense + Top-24 BM25 and fuses via RRF
        hybrid_response = await self.qdrant.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_q.tolist(),
                    using="dense",
                    filter=rbac_filter,
                    limit=top_k_prefetch,
                    params=models.SearchParams(hnsw_ef=128, exact=False),
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_q.indices.tolist(),
                        values=sparse_q.values.tolist(),
                    ),
                    using="bm25",
                    filter=rbac_filter,
                    limit=top_k_prefetch,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k_prefetch,
            with_payload=True,
        )

        # Extracts fused child hits
        scored_points = hybrid_response.points
        if not scored_points:
            return []

        # Deduplicates child hits up to their unique Parent IDs
        parent_meta_map: Dict[str, Dict[str, Any]] = {}
        for pt in scored_points:
            p_id = pt.payload["parent_id"]
            if p_id not in parent_meta_map:
                parent_meta_map[p_id] = {
                    "parent_id": p_id,
                    "doc_id": pt.payload["doc_id"],
                    "section_path": pt.payload["section_path"],
                    "department": pt.payload["department"],
                    "rrf_score": round(float(pt.score), 5),
                    "matched_child_snippet": pt.payload["child_snippet"],
                }

        # Fetches the full, untruncated Parent Markdown sections from PostgreSQL in one query
        parent_ids = list(parent_meta_map.keys())
        async with self.pg_pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT parent_id, parent_markdown FROM parent_document_chunks WHERE parent_id = ANY(%s);",
                    (parent_ids,),
                )
                rows = await cur.fetchall()

        # Maps `parent_id -> full parent markdown text`
        parent_text_lookup = {r[0]: r[1] for r in rows}
        candidates = []
        for p_id, meta in parent_meta_map.items():
            meta["parent_content"] = parent_text_lookup.get(p_id, meta["matched_child_snippet"])
            candidates.append(meta)

        # Pairs the user query with every candidate Parent document for Cross-Encoder scoring
        pairs = [[query, c["parent_content"]] for c in candidates]
        # Runs the Cross-Encoder inside our bounded semaphore thread pool so FastAPI stays responsive
        async with self.rerank_semaphore:
            raw_logits = await asyncio.to_thread(self.reranker.predict, pairs)

        # Converts raw Cross-Encoder logits into calibrated [0.0, 1.0] relevance probabilities
        for candidate, logit in zip(candidates, raw_logits):
            candidate["rerank_score"] = round(1.0 / (1.0 + math.exp(-float(logit))), 4)

        # Sorts candidates from highest Cross-Encoder score to lowest and returns the Top-K winners
        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return candidates[:top_k_final]
