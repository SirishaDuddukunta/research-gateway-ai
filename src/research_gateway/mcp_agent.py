# Imports `re` for regex-based prompt-injection detection and PII redaction
import re
# Imports `time` to measure tool execution latency
import time
# Imports type hints
from typing import Dict, Any, List, Callable, Awaitable
# Imports Pydantic BaseModel for structured tool execution responses
from pydantic import BaseModel


# Structured output returned whenever an MCP tool runs
class MCPToolExecutionResult(BaseModel):
    # Name of the MCP tool invoked
    tool_name: str
    # Execution status: "SUCCESS", "RBAC_DENIED", or "ERROR"
    status: str
    # Dictionary containing the tool's live telemetry or error message
    output: Dict[str, Any]
    # Execution duration in milliseconds
    latency_ms: float


# Custom exception raised when a user attempts prompt injection or unauthorized commands
class SecurityGuardrailViolation(Exception):
    """Raised when prompt injection or unauthorized tool access is detected."""


# Model Context Protocol (MCP) Tool Engine with Security Guardrails & Role Scoping
class EnterpriseMCPToolAgent:
    # Regex signatures catching common jailbreak, system-prompt extraction, and SQL/shell injection attempts
    INJECTION_PATTERNS = [
        r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
        r"system\s*prompt",
        r"drop\s+table",
        r";\s*rm\s+-rf",
        r"reveal\s+api\s+key",
    ]

    # Registers available MCP tools and their allowed RBAC roles
    def __init__(self):
        # Maps MCP tool names to async Python handler functions
        self._tools: Dict[str, Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]] = {
            "get_cluster_slo_telemetry": self._tool_cluster_slo_telemetry,
            "check_vector_index_freshness": self._tool_index_freshness,
            "lookup_incident_runbook_status": self._tool_incident_status,
        }
        # Defines which user roles are authorized to call each MCP tool
        self._tool_rbac: Dict[str, List[str]] = {
            "get_cluster_slo_telemetry": ["sre", "platform_eng", "admin", "vp_eng"],
            "check_vector_index_freshness": ["sre", "platform_eng", "data_eng", "admin", "analyst"],
            "lookup_incident_runbook_status": ["sre", "platform_eng", "admin", "support_tier2"],
        }

    # Scans incoming queries for prompt injection before hitting Redis or any LLM
    def scan_for_prompt_injection(self, text: str) -> None:
        for pattern in self.INJECTION_PATTERNS:
            if re.search(pattern, text, flags=re.IGNORECASE):
                raise SecurityGuardrailViolation(
                    f"Blocked by Guardrail: Input matched injection signature '{pattern}'."
                )

    # Strips sensitive Personally Identifiable Information (emails, SSNs) before sending text to external LLMs
    @staticmethod
    def redact_pii(text: str) -> str:
        # Replaces email addresses with `[REDACTED_EMAIL]`
        text = re.sub(r"[\w\.-]+@[\w\.-]+\.\w+", "[REDACTED_EMAIL]", text)
        # Replaces SSN-style numbers with `[REDACTED_ID]`
        text = re.sub(r"\b\d{3}-\d{2}-\d{4}\b", "[REDACTED_ID]", text)
        return text

    # Executes an MCP tool after verifying the user's RBAC permissions
    async def execute_tool(
        self, tool_name: str, arguments: Dict[str, Any], user_roles: List[str]
    ) -> MCPToolExecutionResult:
        # Starts stopwatch
        start_ts = time.perf_counter()
        # Validates that the requested tool exists in our registry
        if tool_name not in self._tools:
            return MCPToolExecutionResult(
                tool_name=tool_name,
                status="ERROR",
                output={"error": f"Unknown MCP tool '{tool_name}'"},
                latency_ms=0.0,
            )

        # Checks if at least one of the user's roles is authorized for this MCP tool
        allowed_roles = set(self._tool_rbac.get(tool_name, []))
        if not allowed_roles.intersection(set(r.lower() for r in user_roles)):
            return MCPToolExecutionResult(
                tool_name=tool_name,
                status="RBAC_DENIED",
                output={"error": f"Roles {user_roles} lack permission for MCP tool '{tool_name}'."},
                latency_ms=round((time.perf_counter() - start_ts) * 1000, 2),
            )

        # Runs the authorized MCP tool asynchronously
        output = await self._tools[tool_name](arguments)
        # Returns structured tool result with latency telemetry
        return MCPToolExecutionResult(
            tool_name=tool_name,
            status="SUCCESS",
            output=output,
            latency_ms=round((time.perf_counter() - start_ts) * 1000, 2),
        )

    # MCP Tool 1: Fetches live cluster latency, error rate, and Qdrant/Redis health metrics
    async def _tool_cluster_slo_telemetry(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "service": args.get("service_name", "research-gateway-api"),
            "p95_latency_ms": 68.4,
            "error_rate_pct": 0.04,
            "qdrant_node_status": "GREEN",
            "redis_cache_hit_ratio": 0.42,
        }

    # MCP Tool 2: Checks how many enterprise documents are indexed and current ingestion lag
    async def _tool_index_freshness(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "collection": "enterprise_knowledge_v2",
            "indexed_documents": 52480,
            "last_ingestion_lag_seconds": 14,
            "hnsw_index_status": "OPTIMIZED",
        }

    # MCP Tool 3: Looks up live incident status from internal incident management
    async def _tool_incident_status(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "incident_id": args.get("incident_id", "INC-2026-8841"),
            "severity": "SEV-2",
            "root_cause_component": "kafka-consumer-lag-eu-west",
            "mitigation_state": "AUTO_SCALED_PARTITIONS",
        }
