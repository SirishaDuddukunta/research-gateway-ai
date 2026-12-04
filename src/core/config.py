# Imports `lru_cache` so we only read the `.env` file once and reuse the cached Settings object
from functools import lru_cache
# Imports `BaseSettings` (auto-reads `.env` variables) and `SettingsConfigDict` (configures `.env` path)
from pydantic_settings import BaseSettings, SettingsConfigDict


# Defines a strongly-typed configuration class for the entire application
class Settings(BaseSettings):
    # Tells Pydantic to load variables from `.env`, use UTF-8 encoding, and ignore extra unrelated env vars
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Human-readable name of our microservice shown in FastAPI Swagger docs
    APP_NAME: str = "Research Gateway AI"
    # Current version number of the platform
    APP_VERSION: str = "2.1.0"
    # Deployment environment label ("production", "staging", or "local")
    ENVIRONMENT: str = "production"

    # --------------------------------------------------------------------------
    # LLM Provider & Token-Aware Model Routing Settings
    # --------------------------------------------------------------------------
    # Secret API key for Groq (overridden automatically by GROQ_API_KEY in your `.env` file)
    GROQ_API_KEY: str = "gsk_placeholder"
    # Small, fast, ultra-cheap 8B model used for intent classification & simple routing
    FAST_MODEL_ID: str = "llama-3.1-8b-instant"
    # Large, smart 70B reasoning model used for multi-hop synthesis & G-Eval auditing
    REASONING_MODEL_ID: str = "llama-3.3-70b-versatile"
    # If a prompt exceeds 1,200 tokens, automatically upgrade to the 70B reasoning model
    ROUTER_TOKEN_THRESHOLD: int = 1200
    # If a query's complexity score is >= 0.55 (on a 0-to-1 scale), upgrade to the 70B model
    ROUTER_COMPLEXITY_THRESHOLD: float = 0.55

    # --------------------------------------------------------------------------
    # Qdrant Hybrid Vector Database & Cross-Encoder Reranker Settings
    # --------------------------------------------------------------------------
    # HTTP URL where Qdrant is running
    QDRANT_URL: str = "http://localhost:6333"
    # Name of the Qdrant collection storing our enterprise document chunks
    QDRANT_COLLECTION: str = "enterprise_knowledge_v2"
    # Hugging Face Bi-Encoder model used to turn text into 384-number meaning vectors
    DENSE_EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    # Vector size (must match the 384 output dimensions of `bge-small-en-v1.5`)
    DENSE_VECTOR_DIM: int = 384
    # FastEmbed sparse model that computes BM25 keyword weights for exact code/term matching
    SPARSE_BM25_MODEL: str = "Qdrant/bm25"
    # Cross-Encoder model that reads (query + parent chunk) side-by-side to score true relevance
    CROSS_ENCODER_MODEL: str = "BAAI/bge-reranker-base"
    # Limits simultaneous CPU/GPU reranking jobs to 4 so concurrent traffic never overloads RAM
    RERANK_CONCURRENCY_LIMIT: int = 4

    # --------------------------------------------------------------------------
    # PostgreSQL Settings (LangGraph Checkpointing + Parent Document Store)
    # --------------------------------------------------------------------------
    # PostgreSQL connection string matching the credentials in `docker-compose.yml`
    POSTGRES_DSN: str = "postgresql://rg_admin:rg_secret_password@localhost:5432/research_gateway"
    # Minimum number of open database connections kept warm in the pool
    PG_POOL_MIN_SIZE: int = 5
    # Maximum number of concurrent database connections allowed under heavy load
    PG_POOL_MAX_SIZE: int = 25

    # --------------------------------------------------------------------------
    # Redis Multi-Tier Semantic Cache Settings
    # --------------------------------------------------------------------------
    # Redis connection URL matching `docker-compose.yml`
    REDIS_URL: str = "redis://localhost:6379/0"
    # Name of the RediSearch HNSW vector index inside Redis
    SEMANTIC_CACHE_INDEX: str = "idx:rg_semantic_cache"
    # Minimum Cosine similarity (0.94 = 94% identical meaning) required for a Tier-2 cache hit
    SEMANTIC_CACHE_SIMILARITY_THRESHOLD: float = 0.94
    # Cache Time-To-Live in seconds (86400 seconds = 24 hours before auto-expiration)
    SEMANTIC_CACHE_TTL_SECONDS: int = 86400

    # --------------------------------------------------------------------------
    # Agent2Agent (A2A) Peer Delegation & Security Settings
    # --------------------------------------------------------------------------
    # Secret key used to generate HMAC-SHA256 cryptographic signatures between peer agents
    A2A_SHARED_SECRET: str = "prod-hmac-secret-change-in-vault"
    # Endpoint URL for Peer Agent 1 (IngestIQ document extraction service)
    INGESTIQ_AGENT_URL: str = "http://localhost:8001/a2a/rpc"
    # Endpoint URL for Peer Agent 2 (GraphBridger Text-to-SQL & Knowledge Graph service)
    GRAPHBRIDGER_AGENT_URL: str = "http://localhost:8002/a2a/rpc"

    # --------------------------------------------------------------------------
    # Langfuse Observability & Trajectory Tracing Settings
    # --------------------------------------------------------------------------
    # Optional public key for Langfuse tracing (if empty, traces still log cleanly to stdout JSON)
    LANGFUSE_PUBLIC_KEY: str = ""
    # Optional secret key for Langfuse tracing
    LANGFUSE_SECRET_KEY: str = ""
    # Langfuse server URL
    LANGFUSE_HOST: str = "https://cloud.langfuse.com"


# `@lru_cache` ensures `Settings()` is instantiated once and shared across all modules
@lru_cache
def get_settings() -> Settings:
    # Returns the singleton Settings instance
    return Settings()
