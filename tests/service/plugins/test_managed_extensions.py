# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Exercise the bundle lifecycle through the same loaders used to build chat profiles."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from chrys.extensions import Extension, ImageData, ToolContext, ToolOutput, TurnContext
from chrys.foundation.config.settings import Settings
from chrys.foundation.models.invocations import InvocationOrigin
from chrys.foundation.models.session_env import SessionEnvironment
from chrys.foundation.platform import get_platform
from chrys.foundation.tool_call_context import get_tool_context
from chrys.service.extension_runtime import current_extension_scope
from chrys.service.plugins.bindings import BindingEdit
from chrys.service.plugins.managed_extensions import prepare_extensions, prepared_extension
from chrys.service.plugins.plan import apply_plan, plan_configure, plan_disable, plan_install
from chrys.service.plugins.resolver import resolve_effective_view, verify_managed_admission
from chrys.service.plugins.runtime import read_catalog
from chrys.service.profiles.agents.schema import ToolsConfig
from chrys.service.tools.packs import ToolBuild, assemble_extensions

_MANIFEST = """\
plugin_api: 1
id: acme/check
version: 1.0.0
settings:
  strict: {type: boolean, default: true}
  internal: {type: string, default: private}
components:
  shortcut/check: {path: check.md, uses: [{ref: extension/checks, tools: [lint_check]}]}
  extension/checks:
    path: checks
    runtime: host
    settings: [strict]
    exports: {tools: [lint_check], observers: [on_user_input]}
"""
_MODULE = '''\
from chrys.extensions import Extension, ToolContext
from .helper import label

extension = Extension()

@extension.tool
async def lint_check(ctx:ToolContext) -> str:
    """Check this project."""
    return label if ctx.settings["strict"] else "off"

@extension.on_user_input
async def before(event):
    pass
'''


def _install(tmp_path: Path, *, module: str = _MODULE) -> Path:
    package = tmp_path / "package"
    (package / "checks").mkdir(parents=True)
    (package / "icode.plugin.yaml").write_text(_MANIFEST, encoding="utf-8")
    (package / "check.md").write_text("Use lint_check.", encoding="utf-8")
    (package / "checks/__init__.py").write_text(module, encoding="utf-8")
    (package / "checks/helper.py").write_text('label="checked"', encoding="utf-8")
    directory = get_platform().config_dir
    plan, source = plan_install(directory, str(package), scope="user")
    apply_plan(directory, plan, fetched_source=source, confirm_digest=plan.plan_digest)
    edit = BindingEdit(consumer="Code", attach=("extensions=extension/checks",))
    attach = plan_configure(directory, "acme/check", scope="user", bindings=edit)
    apply_plan(directory, attach, confirm_digest=attach.plan_digest)
    return directory


def test_required_extension_with_tool_hooks_is_mandatory_even_on_an_optional_edge() -> None:
    from chrys.service.plugins.bindings import Choices, compile_bindings
    from chrys.service.plugins.manifest import parse_package_manifest

    manifest = parse_package_manifest(
        {
            "icode.plugin.yaml": b"""plugin_api: 1
id: acme/check
version: 1.0.0
components:
  agent/check: {path: check.yaml, requires: [extension/review]}
  extension/review: {path: review.py, runtime: host, exports: {after_tool_hooks: [review]}}
bindings:
  agent/check:
    extensions: [{ref: extension/review, optional: true}]
""",
            "check.yaml": b"name: Check\ninstructions: Check the result.\n",
            "review.py": b"pass",
        }
    )
    graph = compile_bindings(manifest, "local", ("agent/check",), {}, Choices(), Choices())
    (review,) = [node for node in graph["nodes"] if node["component"] == "extension/review"]
    assert not review["optional"]


async def test_managed_extension_and_shortcut(tmp_path: Path) -> None:
    directory = _install(tmp_path)
    catalog = read_catalog(tmp_path)
    entries = catalog.extensions["chat:Code"]
    (item,) = entries
    (shortcut,) = resolve_effective_view(directory, primary_cwd=str(tmp_path), kind="shortcut").shortcuts
    assert not verify_managed_admission(directory, str(tmp_path), skill_pins=None, shortcut_pin=shortcut.pin)
    await prepare_extensions(entries, str(tmp_path))
    build = ToolBuild(ToolsConfig(), "Code", SessionEnvironment(str(tmp_path), get_platform()), Settings(), vision=True)
    parts = await assemble_extensions(build, [], taken=[], managed=entries)
    assert verify_managed_admission(
        directory, str(tmp_path), skill_pins=None, shortcut_pin=shortcut.pin, extensions=parts.details
    )
    assert parts.details[item.id].observers == ["on_user_input"]
    assert get_tool_context(parts.tools[0]) == {"plugin_binding": item.binding}
    context = parts.runtimes[0].context
    assert context.settings == {"strict": True}
    assert context.binding_id == item.binding and context.data_format == "1"
    assert context.model_capabilities == {"vision"} and not context._uses_model
    assert context.data_dir.name == item.partition
    module = prepared_extension(item)
    assert isinstance(module, Extension)
    scope = parts.new_scope(list(parts.tools))
    await scope.activate(InvocationOrigin("turn", "s1", "turn-1", None))
    try:
        with current_extension_scope.set(scope):
            assert await parts.tools[0].invoke(arguments={}, skip_parsing=True) == "checked"
    finally:
        await scope.aclose()
    assert read_catalog(tmp_path).extensions == catalog.extensions
    with pytest.raises(ValueError, match="already in use"):
        await assemble_extensions(build, [], taken=["lint_check"], managed=entries)
    with pytest.raises(ValueError, match="Restart"):
        await prepare_extensions([replace(item, revision="another")], str(tmp_path))


async def test_binding_identity_survives_settings_changes_but_grant_does_not(tmp_path: Path) -> None:
    from chrys.service.extension_runtime import ExtensionScope
    from chrys.service.extensions import bind_extension

    directory = _install(tmp_path)
    (before,) = read_catalog(tmp_path).extensions["chat:Code"]
    plan = plan_configure(directory, "acme/check", scope="user", set_values={"strict": False})
    apply_plan(directory, plan, confirm_digest=plan.plan_digest)
    (after,) = read_catalog(tmp_path).extensions["chat:Code"]
    assert after.binding == before.binding
    assert after.authorization != before.authorization
    assert after.settings == {"strict": False}

    extension = Extension()
    snapshots = []

    class Instance:
        def snapshot(self):
            return b"previous"

        async def aclose(self):
            pass

    @extension.runtime
    async def create(ctx: ToolContext):
        snapshots.append(ctx.snapshot)
        return Instance()

    @extension.on_user_input
    async def observe(event):
        pass

    origin = InvocationOrigin("turn", "s", "turn", None)
    build = ToolBuild(ToolsConfig(), "Code", SessionEnvironment(str(tmp_path), get_platform()), Settings())
    state = {"messages": []}
    for item in (before, before, after):
        runtime = bind_extension(item.id, extension, build, managed=item).runtime
        assert runtime
        scope = ExtensionScope([runtime], lambda _: ())
        await scope.activate(origin, state)
        try:
            assert scope.events
            assert scope.events.history.accept("input") is (len(snapshots) != 2)
            scope.checkpoint(state)
        finally:
            await scope.aclose()
    assert snapshots == [None, b"previous", None]


@pytest.mark.parametrize("changed_grant", [False, True])
async def test_guided_retry_after_failed_admission_keeps_only_current_observer_inputs(
    tmp_path: Path, changed_grant: bool
):
    from chrys.extensions import RuntimeDeclaration
    from chrys.foundation.models.invocations import current_invocation_origin
    from chrys.foundation.trajectory.ids import new_analytics_id
    from chrys.foundation.trajectory.metadata import ANALYTICS_ITEM_ID_KEY
    from chrys.kernel import Message
    from chrys.service.extension_runtime import ExtensionScope
    from chrys.service.extension_state import HistoryEdit
    from chrys.service.extensions import bind_extension

    _install(tmp_path)
    (item,) = read_catalog(tmp_path).extensions["chat:Code"]
    extension = Extension()
    seen = []

    @extension.on_user_input
    async def observe(event):
        seen.append(event.text)

    build = ToolBuild(ToolsConfig(), "Code", SessionEnvironment(str(tmp_path), get_platform()), Settings())
    runtime = bind_extension(item.id, extension, build, managed=item).runtime
    assert runtime

    async def unavailable(ctx):
        raise RuntimeError("optional observer unavailable")

    optional = replace(runtime, extension_id="optional", required=False, declaration=RuntimeDeclaration(unavailable, 1))
    state = {"messages": []}
    for text in ("original", "note"):
        if changed_grant and text == "note":
            runtime = replace(runtime, authorization="new-grant")
        scope = ExtensionScope([runtime, optional], lambda _: ())
        key = new_analytics_id()
        edit = HistoryEdit(state, opening_id=key, scope=scope)
        state["messages"].append(Message("user", [text], additional_properties={ANALYTICS_ITEM_ID_KEY: key}))
        edit.commit(state)
        await scope.aclose()

    scope = ExtensionScope([runtime, optional], lambda _: ())
    origin = InvocationOrigin("turn", "s", "turn", None)
    try:
        with current_invocation_origin.set(origin):
            await scope.activate(origin, state)
            assert scope.events
            await scope.events.begin([Message("user", ["retry"])], history=state["messages"])
        assert seen == (["note", "retry"] if changed_grant else ["original", "note", "retry"])
    finally:
        await scope.aclose()


async def test_failed_history_invalidation_withholds_context_and_snapshot_until_reset(tmp_path: Path) -> None:
    from chrys.extensions import ContextUpdate
    from chrys.foundation.models.invocations import current_invocation_origin
    from chrys.kernel import AgentSession, Message
    from chrys.kernel.context_delivery import ContextDelivery
    from chrys.kernel.context_plan import Ledger, Target
    from chrys.service.extension_context import DynamicContext
    from chrys.service.extension_runtime import ExtensionScope
    from chrys.service.extension_state import restore, snapshot_for
    from chrys.service.extensions import bind_extension

    _install(tmp_path)
    (item,) = read_catalog(tmp_path).extensions["chat:Code"]
    extension = Extension()
    changes = []
    requests = []
    failing = True

    class Instance:
        def snapshot(self):
            return b"state"

        async def aclose(self):
            pass

    @extension.runtime
    async def create(ctx):
        return Instance()

    @extension.on_history_change
    async def change(event):
        changes.append(event.reset)
        if failing:
            raise RuntimeError("could not invalidate")

    @extension.before_model
    async def produce(request):
        requests.append(request)
        return ContextUpdate("key", "fresh")

    healthy = Extension()
    healthy_requests = []

    @healthy.before_model
    async def keep(request):
        healthy_requests.append(request)
        return ContextUpdate("key", "stable")

    async def publish(event):
        pytest.fail("collect does not publish")

    build = ToolBuild(ToolsConfig(), "Code", SessionEnvironment(str(tmp_path), get_platform()), Settings())
    runtime = bind_extension(item.id, extension, build, managed=item).runtime
    peer = bind_extension("native", healthy, build).runtime
    assert runtime and peer
    scope = ExtensionScope([runtime, peer], lambda _: ())
    origin = InvocationOrigin("turn", "s", "turn", None)
    session = AgentSession()
    delivery = session.context_delivery = ContextDelivery()
    state = session.state.setdefault("chrys_history", {})
    old = Target(f"main@{item.authorization}", item.id, "key", 1, "obsolete")
    other = Target("main", "native", "key", 1, "keep")
    Ledger((old, other)).save(state)
    try:
        with current_invocation_origin.set(origin):
            await scope.activate(origin)
            assert scope.events
            source = DynamicContext(scope.events, origin, publish)
            plan = delivery.begin(session, False, None).prepare({}, len)
            messages = [Message("user", ["first"])]
            assert (await source.collect(plan, messages)).result.targets[0].text == "fresh"
            await scope.events.change("withdraw", ("removed",))
            assert (await source.collect(plan, messages)).result.targets[0].text is None
            assert changes == [False, True]
            scope.checkpoint(state)
            assert snapshot_for(restore(state), runtime.state_key) is None
            assert Ledger.load(state).targets == (replace(old, version=2, text=None), other)
            messages.append(Message("user", ["next"]))
            assert (await source.collect(plan, messages)).result.targets[0].text is None
            assert len(requests) == 1

            failing = False
            scope.events._budget = 0  # The previous tool batch used the observation budget.
            # Same input as the failed collection. Only the recovered producer needs to run.
            recovered = await source.collect(plan, messages)
            assert changes[-1] and requests[-1].states[0].text is None
            assert recovered.result.targets[0].text == "fresh"
            assert (await source.collect(plan, messages)).result == recovered.result
            assert len(requests) == len(healthy_requests) == 2
            assert recovered.result.targets[1].text == "stable"
            scope.checkpoint(state)
            assert snapshot_for(restore(state), runtime.state_key) == b"state"
    finally:
        await scope.aclose()


async def test_missing_runtime_snapshot_withdraws_only_its_own_context(tmp_path: Path) -> None:
    from chrys.kernel.context_plan import Ledger, Target
    from chrys.service.extension_runtime import ExtensionScope
    from chrys.service.extensions import bind_extension

    _install(tmp_path)
    (item,) = read_catalog(tmp_path).extensions["chat:Code"]
    extension = Extension()

    class Instance:
        def snapshot(self):
            return b"saved"

        async def aclose(self):
            pass

    @extension.runtime
    async def create(ctx: ToolContext):
        return Instance()

    @extension.before_model
    async def produce(request):
        return None

    build = ToolBuild(ToolsConfig(), "Code", SessionEnvironment(str(tmp_path), get_platform()), Settings())
    runtime = bind_extension(item.id, extension, build, managed=item).runtime
    assert runtime
    target = Target(f"main@{item.authorization}", item.id, "key", 1, "pending", "label")
    other = Target("main", "native", "key", 1, "keep")
    state = {}
    Ledger((target, other)).save(state)
    scope = ExtensionScope([runtime], lambda _: ())
    await scope.activate(InvocationOrigin("turn", "s", "turn", None), state)
    try:
        assert Ledger.load(state).targets == (replace(target, version=2, text=None, display=None), other)
    finally:
        await scope.aclose()


async def test_revocation_before_first_import(tmp_path: Path) -> None:
    directory = _install(tmp_path)
    entries = read_catalog(tmp_path).extensions["chat:Code"]
    plan = plan_disable(directory, "acme/check", scope="user")
    apply_plan(directory, plan, confirm_digest=plan.plan_digest)
    with pytest.raises(ValueError, match="authorization changed"):
        await prepare_extensions(entries, str(tmp_path))


async def test_declared_exports_checked_before_callbacks(tmp_path: Path) -> None:
    _install(tmp_path, module=_MODULE.replace("lint_check", "other_tool"))
    entries = read_catalog(tmp_path).extensions["chat:Code"]
    await prepare_extensions(entries, str(tmp_path))
    problem = prepared_extension(entries[0])
    assert isinstance(problem, str) and "exports.tools" in problem


@pytest.mark.parametrize("cls", [ToolContext, TurnContext])
def test_read_only_settings(tmp_path: Path, cls: type[ToolContext]) -> None:
    settings = {"data": [{"active": True}]}
    ctx = cls.for_testing(tmp_path, settings=settings, binding_id="example")
    settings["data"][0]["active"] = False
    assert ctx.settings["data"] == ({"active": True},)
    with pytest.raises(TypeError):
        ctx.settings["data"][0]["active"] = False


@pytest.mark.parametrize("cancel_spill", [False, True])
async def test_bound_tool_returns_validated_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel_spill: bool
) -> None:
    from base64 import b64encode
    from io import BytesIO

    from PIL import Image

    from chrys.kernel.tools import SyncToolCancelledAfterCompletion
    from chrys.service.extensions import bind_extension

    data = BytesIO()
    Image.new("RGB", (4, 3)).save(data, format="PNG")
    extension = Extension()

    @extension.tool
    async def capture() -> ToolOutput:
        """Capture one image."""
        return ToolOutput("long output" if cancel_spill else "", (ImageData(data.getvalue(), "image/png"),))

    build = ToolBuild(ToolsConfig(), "Code", SessionEnvironment(str(tmp_path), get_platform()), Settings())
    if cancel_spill:

        async def cancelled(*_args):
            raise SyncToolCancelledAfterCompletion("saved output")

        monkeypatch.setattr("chrys.service.tools.spill.bound_result_text_deferred", cancelled)
    (tool,) = bind_extension("capture", extension, build).tools
    if cancel_spill:
        with pytest.raises(SyncToolCancelledAfterCompletion) as caught:
            await tool.invoke(arguments={}, skip_parsing=True)
        text, image = caught.value.completed_result
        assert text.text == "saved output"
    else:
        (image,) = await tool.invoke(arguments={}, skip_parsing=True)
    assert image.media_type == "image/png"
    assert image.uri == f"data:image/png;base64,{b64encode(data.getvalue()).decode()}"
    assert image.additional_properties["width"] == 4
