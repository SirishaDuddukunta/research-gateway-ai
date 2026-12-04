# Imports `json` to format logs as machine-readable JSON lines (standard for Datadog/ELK/CloudWatch)
import json
# Imports Python's built-in `logging` module
import logging
# Imports `contextmanager` so we can wrap an entire request lifecycle in a `with tracer.trace_request(...):` block
from contextlib import contextmanager
# Imports timezone-aware UTC timestamps for accurate audit trails
from datetime import datetime, timezone
# Imports type hints for cleaner, self-documenting function signatures
from typing import Dict, Any, Optional
# Imports the Langfuse SDK for visual multi-agent trajectory tracing
from langfuse import Langfuse
# Imports our application settings
from src.core.config import get_settings

# Loads the singleton configuration object
settings = get_settings()

# Creates a dedicated logger named "research_gateway"
logger = logging.getLogger("research_gateway")
# Prevents adding duplicate handlers if this file is imported multiple times
if not logger.handlers:
    # Sends log output to standard console stdout (captured automatically by Docker/Kubernetes)
    handler = logging.StreamHandler()
    # Prints the raw message string without extra prefix clutter (since our message is already valid JSON)
    handler.setFormatter(logging.Formatter("%(message)s"))
    # Attaches the console handler to our logger
    logger.addHandler(handler)
    # Sets minimum log level to INFO
    logger.setLevel(logging.INFO)


# Unified observability class combining structured JSON audit logs and Langfuse traces
class TrajectoryTracer:
    # Runs once when TrajectoryTracer is created
    def __init__(self):
        # Enables Langfuse cloud tracing only if both public and secret API keys are provided in `.env`
        self.enabled = bool(settings.LANGFUSE_PUBLIC_KEY and settings.LANGFUSE_SECRET_KEY)
        # Initializes the Langfuse client variable as None by default
        self.client: Optional[Langfuse] = None
        # If Langfuse keys exist, connect to Langfuse
        if self.enabled:
            self.client = Langfuse(
                public_key=settings.LANGFUSE_PUBLIC_KEY,
                secret_key=settings.LANGFUSE_SECRET_KEY,
                host=settings.LANGFUSE_HOST,
            )

    # Emits a structured JSON audit log line for compliance, latency tracking, and debugging
    def emit_audit_event(self, event_type: str, trace_id: str, payload: Dict[str, Any]) -> None:
        # Builds a dictionary containing UTC timestamp, service name, event type, trace ID, and custom fields
        record = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "service": settings.APP_NAME,
            "event_type": event_type,
            "trace_id": trace_id,
            **payload,
        }
        # Serializes the dictionary into a single-line JSON string and writes it to stdout
        logger.info(json.dumps(record, default=str))

    # Context manager that wraps a multi-agent execution and flushes traces when finished
    @contextmanager
    def trace_request(self, trace_id: str, user_roles: list[str], tenant_id: str, query: str):
        # Holds the active Langfuse trace object (if Langfuse is enabled)
        lf_trace = None
        # Starts a new Langfuse trajectory trace tagged with tenant and user RBAC roles
        if self.client:
            lf_trace = self.client.trace(
                id=trace_id,
                name="research_gateway_orchestration",
                metadata={"tenant_id": tenant_id, "user_roles": user_roles},
                input={"query": query},
            )
        try:
            # Hands control back to the code inside the `with` block
            yield lf_trace
        finally:
            # Ensures buffered trace events are sent to Langfuse even if an error occurred
            if self.client:
                self.client.flush()


# Creates a single global `tracer` instance that any module can import and use
tracer = TrajectoryTracer()
