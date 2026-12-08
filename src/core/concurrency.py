# Imports `asyncio` to offload blocking CPU work to threads and throttle concurrent operations
import asyncio
# Imports generic typing helpers so `run_cpu_bound` preserves the wrapped function's return type
from typing import Any, Callable, TypeVar

# Generic return type variable for `run_cpu_bound`
T = TypeVar("T")

# Cap concurrent CPU-bound PyTorch embedding/reranker calls so threads don't thrash
CPU_MODEL_SEMAPHORE = asyncio.Semaphore(4)

# Cap concurrent outbound Groq LLM calls to avoid 429 rate-limit storms
LLM_API_SEMAPHORE = asyncio.Semaphore(20)


async def run_cpu_bound(fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Run blocking SentenceTransformer / CrossEncoder / FastEmbed calls off the event loop."""
    # Acquire a CPU concurrency slot before spawning a worker thread
    async with CPU_MODEL_SEMAPHORE:
        # Execute the synchronous model call in a background thread so FastAPI stays responsive
        return await asyncio.to_thread(fn, *args, **kwargs)


async def run_llm_bounded(coro: Any) -> Any:
    """Bound concurrent outbound LLM API calls with a semaphore."""
    # Acquire an outbound LLM slot before awaiting the API coroutine
    async with LLM_API_SEMAPHORE:
        return await coro
