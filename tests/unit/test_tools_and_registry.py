"""Tool decorator + registry tests."""

from __future__ import annotations

from typing import Annotated

import pytest

from ghemud_agentkit import SideEffects, ToolRegistry, tool
from ghemud_agentkit.errors import DuplicateToolError, InvalidToolNameError, ToolNotFoundError
from ghemud_agentkit.tools.base import Example, RiskLevel, Tool, ToolContext, ToolSpec
from ghemud_agentkit.tools.decorator import FunctionTool


def test_bare_decorator_wraps_function() -> None:
    @tool
    def greet(name: str) -> str:
        """Say hello."""
        return f"hello {name}"

    assert isinstance(greet, FunctionTool)
    assert greet.spec.name == "greet"
    assert greet.spec.description == "Say hello."
    assert greet.spec.args_schema["properties"]["name"] == {"type": "string"}


def test_configured_decorator_overrides() -> None:
    @tool(name="custom.name", description="Custom description", tags={"x"}, timeout=5.0)
    def fn(a: int) -> int:
        """Original docstring."""
        return a

    assert fn.spec.name == "custom.name"
    assert fn.spec.description == "Custom description"
    assert fn.spec.timeout == 5.0
    assert fn.spec.tags == {"x"}


@pytest.mark.parametrize(
    "bad_name",
    ["BadName", "has space", "trailing.", "-leading", "a" * 100, "", "dot..double"],
)
def test_invalid_tool_names_rejected(bad_name: str) -> None:
    with pytest.raises(InvalidToolNameError):
        ToolSpec(name=bad_name, description="")


def test_side_effects_imply_capabilities() -> None:
    @tool(side_effects=SideEffects(network=True, writes_fs=True))
    def sync_and_save(url: str, path: str) -> str:  # pragma: no cover
        return "done"

    assert "network.request" in sync_and_save.spec.capabilities
    assert "filesystem.write" in sync_and_save.spec.capabilities


def test_risk_level_derivation() -> None:
    @tool
    def pure_fn(x: int) -> int:  # pragma: no cover
        return x

    @tool(side_effects=SideEffects(writes_fs=True))
    def writer(path: str) -> str:  # pragma: no cover
        return path

    @tool(side_effects=SideEffects(external=True))
    def charge(amount: float) -> str:  # pragma: no cover
        return "charged"

    assert pure_fn.spec.risk_level == RiskLevel.SAFE
    assert writer.spec.risk_level == RiskLevel.MEDIUM
    assert charge.spec.risk_level == RiskLevel.HIGH


def test_pure_tools_default_idempotent() -> None:
    @tool
    def pure(x: int) -> int:  # pragma: no cover
        return x

    assert pure.spec.idempotent is True


def test_non_idempotent_retryable_rejected() -> None:
    with pytest.raises(ValueError, match="idempotent"):

        @tool(retryable=True, idempotent=False)
        def dangerous(x: int) -> int:  # pragma: no cover
            return x


def test_secret_fields_collected_from_annotations() -> None:
    @tool
    def login(user: str, password: Annotated[str, {"secret": True}]) -> str:  # pragma: no cover
        return user

    assert "password" in login.spec.secret_fields


def test_ctx_parameter_excluded_from_schema() -> None:
    @tool
    def with_ctx(ctx: ToolContext, path: str) -> str:  # pragma: no cover - schema target
        return path

    assert with_ctx.takes_ctx is True
    assert set(with_ctx.spec.args_schema["properties"]) == {"path"}


def test_string_annotations_ctx_detection() -> None:
    # PEP 563 modules annotate with strings; ctx detection must still work
    @tool
    def stringy(ctx: ToolContext, path: str) -> str:  # pragma: no cover - schema target
        return path

    assert stringy.takes_ctx is True
    assert set(stringy.spec.args_schema["properties"]) == {"path"}


def test_async_tools_supported() -> None:
    @tool
    async def fetch(url: str) -> str:  # pragma: no cover
        return url

    assert fetch.is_async is True


def test_examples_embedded_in_discovery_document() -> None:
    @tool(examples=(Example(args={"a": 1, "b": 2}, description="Basic addition", returns=3),))
    def add(a: int, b: int) -> int:  # pragma: no cover
        return a + b

    doc = add.spec.discovery_document()
    assert doc["examples"][0]["args"] == {"a": 1, "b": 2}
    assert "capabilities" not in doc  # policy metadata not model-visible


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def _make_tool(name: str, value: int = 1) -> Tool:
    @tool(name=name)
    def fn(x: int = value) -> int:  # pragma: no cover
        return x

    return fn


def test_register_and_lookup() -> None:
    registry = ToolRegistry()
    registry.register(_make_tool("alpha"))
    assert registry.has("alpha")
    assert registry.names() == ["alpha"]
    assert registry.get("alpha").spec.name == "alpha"


def test_duplicate_registration_blocked() -> None:
    registry = ToolRegistry()
    registry.register(_make_tool("alpha"))
    with pytest.raises(DuplicateToolError):
        registry.register(_make_tool("alpha"))
    # explicit replacement succeeds
    registry.register(_make_tool("alpha", value=2), replace=True)
    assert len(registry) == 1


def test_unknown_tool_lookup_raises() -> None:
    registry = ToolRegistry()
    with pytest.raises(ToolNotFoundError):
        registry.get("ghost")


def test_namespaced_registry_qualifies_names() -> None:
    registry = ToolRegistry(namespace="fs")
    registry.register(_make_tool("read"))
    assert registry.names() == ["fs.read"]
    assert registry.get("fs.read").spec.name == "fs.read"


def test_filtering_by_tags_capability_and_risk() -> None:
    registry = ToolRegistry()
    registry.register(_make_tool("safe_tool"))

    @tool(capabilities={"network.request"}, tags={"net"})
    def net_fn(url: str) -> str:  # pragma: no cover
        return url

    registry.register(net_fn)
    assert [s.name for s in registry.filter(capability="network.request")] == ["net_fn"]
    assert [s.name for s in registry.filter(tags={"net"})] == ["net_fn"]
    assert [s.name for s in registry.filter(name_pattern="safe*")] == ["safe_tool"]


def test_snapshot_is_immutable() -> None:
    registry = ToolRegistry()
    registry.register(_make_tool("alpha"))
    snapshot = registry.snapshot()
    registry.register(_make_tool("beta"))
    # snapshot unaffected by later registration
    assert snapshot.names() == ["alpha"]
    with pytest.raises(ToolNotFoundError):
        snapshot.get("beta")


def test_discovery_documents_are_model_facing() -> None:
    registry = ToolRegistry()
    registry.register(_make_tool("alpha"))
    docs = registry.discovery_documents()
    assert docs[0]["name"] == "alpha"
    assert "parameters" in docs[0]


def test_composite_registry_first_match_wins() -> None:
    from ghemud_agentkit.registry import CompositeToolRegistry

    first = ToolRegistry()
    first.register(_make_tool("shared", value=1))
    second = ToolRegistry()
    second.register(_make_tool("shared", value=2))

    composite = CompositeToolRegistry([first, second])
    assert composite.get("shared").spec.name == "shared"
    conflicts = composite.conflicts()
    assert "shared" in conflicts
    assert len(conflicts["shared"]) == 2


def test_composite_snapshot_prefers_first_registry() -> None:
    from ghemud_agentkit.registry import CompositeToolRegistry

    first = ToolRegistry()
    first.register(_make_tool("only_in_first"))
    second = ToolRegistry()
    second.register(_make_tool("only_in_second"))
    composite = CompositeToolRegistry([first, second])

    snapshot = composite.snapshot()
    assert set(snapshot.names()) == {"only_in_first", "only_in_second"}
    assert composite.names() == ["only_in_first", "only_in_second"]
