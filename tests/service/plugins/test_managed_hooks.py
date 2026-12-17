# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Managed hook compile, merge and dispatch-time authorization."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from chrys.service.hooks.events import HookEvent
from chrys.service.hooks.loader import merge_hooks_files
from chrys.service.hooks.manager import HookManager
from chrys.service.hooks.operation import HookOperation
from chrys.service.hooks.runner import HookResult, HookRunner
from chrys.service.hooks.schema import HooksFile
from chrys.service.plugins import managed_hooks as mh
from chrys.service.plugins import resolver
from chrys.service.plugins.errors import ManifestError
from chrys.service.plugins.manifest import ComponentSpec, InputSpec, PluginManifest, ResourceSpec

HOOK_YAML = b"""
version: 1
hooks:
  - id: format
    event: before_tool_call
    run: {type: script, path: format.py}
    execution: {mode: blocking}
"""


def _manifest(*, bindings: dict[str, Any] | None = None, resources: dict[str, ResourceSpec] | None = None):
    comp = ComponentSpec("hook/format", "hook", "format", "hooks/format.yaml", False, entry="format")
    return PluginManifest(
        plugin_api=1,
        plugin_id="acme/tools",
        version="1.0.0",
        components={comp.component_id: comp},
        inputs={
            "token": InputSpec("token", "secret"),
            "py": InputSpec("py", "interpreter"),
        },
        resources=resources or {},
        bindings={"hook/format": bindings} if bindings else {},
    ), comp


def _files(hook: bytes = HOOK_YAML) -> dict[str, bytes]:
    return {"hooks/format.yaml": hook, "hooks/format.py": b"print('x')\n"}


def test_compile_fixes_script_and_keeps_secret_as_reference() -> None:
    manifest, comp = _manifest(
        bindings={"env": {"API_TOKEN": {"input": "token", "prefix": "Bearer "}}, "args": ["--fast"]}
    )
    node = mh.compile_hook(manifest, comp, _files(), {}, {"token": {"env": "FORMAT_TOKEN"}})

    assert node["script"]["path"] == "hooks/format.py"
    assert node["script"]["sha256"] == hashlib.sha256(b"print('x')\n").hexdigest()
    assert node["env"]["API_TOKEN"] == {"env": "FORMAT_TOKEN", "prefix": "Bearer "}
    assert node["args"] == ["--fast"]
    assert node["entry"]["execution"]["on_error"] == "block"
    assert "FORMAT_TOKEN_VALUE" not in json.dumps(node)


def test_compile_rejects_escaping_script_path() -> None:
    manifest, comp = _manifest()
    hook = HOOK_YAML.replace(b"format.py", b"../../evil.py")
    with pytest.raises(ManifestError):
        mh.compile_hook(manifest, comp, _files(hook), {}, {})


def test_compile_rejects_path_written_twice() -> None:
    res = ResourceSpec("exec/format", "exec", "format", "bin/format.py")
    manifest, comp = _manifest(bindings={"run.path": {"ref": "exec/format"}}, resources={"exec/format": res})
    files = {**_files(), "bin/format.py": b"pass\n"}
    with pytest.raises(ManifestError):
        mh.compile_hook(manifest, comp, files, {}, {})


def test_compile_uses_exec_resource_when_bound() -> None:
    res = ResourceSpec("exec/format", "exec", "format", "bin/format.py")
    manifest, comp = _manifest(bindings={"run.path": {"ref": "exec/format"}}, resources={"exec/format": res})
    hook = HOOK_YAML.replace(b"run: {type: script, path: format.py}", b"run: {type: script}")
    node = mh.compile_hook(manifest, comp, {**_files(hook), "bin/format.py": b"pass\n"}, {}, {})
    assert node["script"]["path"] == "bin/format.py"


def test_compile_rejects_detach_and_durable() -> None:
    manifest, comp = _manifest()
    hook = HOOK_YAML.replace(b"{mode: blocking}", b"{mode: fire_and_forget, detach: true}")
    with pytest.raises(ManifestError):
        mh.compile_hook(manifest, comp, _files(hook), {}, {})
    hook = HOOK_YAML.replace(b"{mode: blocking}", b"{mode: async, delivery: durable}")
    with pytest.raises(ManifestError):
        mh.compile_hook(manifest, comp, _files(hook), {}, {})


def test_compile_rejects_weaker_gate_policy_and_unknown_suffix() -> None:
    manifest, comp = _manifest()
    hook = HOOK_YAML.replace(b"{mode: blocking}", b"{mode: blocking, on_error: warn}")
    with pytest.raises(ManifestError):
        mh.compile_hook(manifest, comp, _files(hook), {}, {})
    odd = HOOK_YAML.replace(b"format.py", b"format.exe")
    with pytest.raises(ManifestError):
        mh.compile_hook(manifest, comp, {**_files(odd), "hooks/format.exe": b"MZ"}, {}, {})


def test_validate_hook_needs_no_inputs() -> None:
    manifest, comp = _manifest(bindings={"env": {"API_TOKEN": {"input": "token"}}})
    mh.validate_hook(manifest, comp, _files())


def _compiled(name: str = "format") -> dict[str, Any]:
    manifest, comp = _manifest()
    node = mh.compile_hook(
        manifest,
        comp,
        _files(HOOK_YAML.replace(b"id: format", f"id: {name}".encode())) if name != "format" else _files(),
        {},
        {},
    )
    return {**node, "execution_scope": "scope"}


def _native(tmp_path: Path, hook_id: str = "native") -> HookManager:
    file = HooksFile(
        hooks=[
            mh.HookConfig(
                id=hook_id,
                event=HookEvent.BEFORE_TOOL_CALL,
                run=mh.HookRun(type="shell", shell="true"),
            )
        ]
    )
    return HookManager(file=file, hooks_dir=tmp_path / "hooks")


def test_merge_appends_after_native_without_mutating(tmp_path: Path) -> None:
    native = _native(tmp_path)
    merged = mh.merge_managed_hooks(native, [(_compiled(), tmp_path, "g1")], str(tmp_path))

    assert merged is not None and merged is not native
    assert [h.id for h in native.file.hooks] == ["native"]
    assert [h.id for h in merged.file.hooks] == ["acme/tools:hook/format", "native"]
    assert isinstance(merged.file.hooks[0], mh.ManagedHookConfig)
    assert merged.file.hooks[0].managed is not None
    assert merged.file.hooks[0].managed.grant_id == "g1"


def test_merge_without_native_and_same_binding_once(tmp_path: Path) -> None:
    node = _compiled()
    merged = mh.merge_managed_hooks(None, [(node, tmp_path, "g1"), (dict(node), tmp_path, "g1")], str(tmp_path))
    assert merged is not None
    assert len(merged.file.hooks) == 1
    assert mh.merge_managed_hooks(None, [], str(tmp_path)) is None


def test_merge_rejects_conflicts(tmp_path: Path) -> None:
    node = _compiled()
    changed = {**node, "args": ["--other"]}
    with pytest.raises(ManifestError):
        mh.merge_managed_hooks(None, [(node, tmp_path, "g1"), (changed, tmp_path, "g2")], str(tmp_path))
    with pytest.raises(ManifestError):
        mh.merge_managed_hooks(_native(tmp_path, node["id"]), [(node, tmp_path, "g1")], str(tmp_path))


def _target(tmp_path: Path) -> mh.ManagedTarget:
    (tmp_path / "hooks").mkdir()
    script = tmp_path / "hooks" / "format.py"
    script.write_bytes(b"print('x')\n")
    return mh.ManagedTarget(
        plugin_id="acme/tools",
        grant_id="g1",
        root=tmp_path,
        script="hooks/format.py",
        script_sha256=hashlib.sha256(b"print('x')\n").hexdigest(),
        direct=False,
        interpreter=None,
        args=("--fast",),
        env=(("API_TOKEN", {"env": "FORMAT_TOKEN", "prefix": "Bearer "}),),
        cwd="",
        fallback_cwd="/work",
        execution_scope="scope",
    )


def _hook(target: mh.ManagedTarget) -> mh.ManagedHookConfig:
    node = _compiled()
    return mh._build(node, target.root, target.grant_id, "/work")


def _effective(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, active: bool, counter: list[int] | None = None
) -> None:
    """Fake the resolver: *active* says whether g1 is in the effective, unmasked activation."""
    monkeypatch.setattr(mh, "get_platform", lambda: SimpleNamespace(config_dir=tmp_path))
    state = SimpleNamespace(
        generation="gen",
        revision=len(counter) if counter is not None else 0,
        resolve_scope=lambda kind, cwd: SimpleNamespace(scope_key="scope"),
    )
    monkeypatch.setattr(mh, "load_state", lambda _dir: state)
    monkeypatch.setattr(resolver, "load_state", lambda _dir: state)
    mh._VERIFIED.clear()
    grant = SimpleNamespace(grant_id="g1")

    def view(*_args: Any, **_kwargs: Any) -> SimpleNamespace:
        if counter is not None:
            counter.append(1)
        status = SimpleNamespace(
            plugin_id="acme/tools",
            status="active" if active else "masked",
            bindings={},
            binding_grants=(grant,) if active else (),
            active_grants=(),
        )
        return SimpleNamespace(plugins=(status,))

    monkeypatch.setattr(mh, "resolve_scope_view", view)


def test_authorize_resolves_secret_only_at_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = _target(tmp_path)
    _effective(monkeypatch, tmp_path, active=True)
    hook = _hook(target)

    monkeypatch.delenv("FORMAT_TOKEN", raising=False)
    with pytest.raises(mh._Refused):
        mh._authorize(target, hook, {"cwd": "/work"})

    monkeypatch.setenv("FORMAT_TOKEN", "s3cret")
    derived = mh._authorize(target, hook, {"cwd": "/work"})
    assert derived.run.type == "command"
    assert derived.run.env["API_TOKEN"] == "Bearer s3cret"
    assert derived.run.args == ["--fast"]
    monkeypatch.setenv("UNDECLARED_API_KEY", "do-not-pass")
    runner = HookRunner(hooks_dir=tmp_path / "hooks")
    invocation = runner._build_invocation(derived, {"cwd": str(tmp_path)})
    try:
        assert invocation.env["API_TOKEN"] == "Bearer s3cret"
        assert "UNDECLARED_API_KEY" not in invocation.env
        assert "uv" not in invocation.cmd
    finally:
        invocation.payload_path.unlink()
        invocation.result_path.unlink()
    assert derived.run.argv[-1].endswith("format.py")


def test_authorize_refuses_masked_activation_and_changed_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _target(tmp_path)
    monkeypatch.setenv("FORMAT_TOKEN", "x")
    hook = _hook(target)

    _effective(monkeypatch, tmp_path, active=False)
    with pytest.raises(mh._Refused):
        mh._authorize(target, hook, {})

    _effective(monkeypatch, tmp_path, active=True)
    (tmp_path / "hooks" / "format.py").write_bytes(b"print('changed')\n")
    with pytest.raises(mh._Refused):
        mh._authorize(target, hook, {})


def test_effective_check_is_cached_per_state_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = _target(tmp_path)
    calls: list[int] = []
    _effective(monkeypatch, tmp_path, active=True, counter=calls)
    mh._verify_effective(target)
    mh._verify_effective(target)
    assert len(calls) == 1


async def test_manager_reports_refusal_instead_of_spawning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _effective(monkeypatch, tmp_path, active=False)
    manager = mh.merge_managed_hooks(None, [(_compiled(), tmp_path, "g1")], str(tmp_path))
    assert manager is not None
    result = await manager._prepare_hook(manager.file.hooks[0], {"cwd": str(tmp_path)})
    assert isinstance(result, HookResult)
    assert result.exit_code is None
    assert "grant" in result.stderr


async def test_withdrawal_during_hook_authorization_prevents_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _target(tmp_path)
    _effective(monkeypatch, tmp_path, active=True)
    manager = mh.merge_managed_hooks(None, [(_compiled(), tmp_path, "g1")], str(tmp_path))
    assert manager is not None
    operation = HookOperation(subject="tool", session_id="s", tool_name="demo")
    prepare = manager._prepare_hook

    async def withdraw(hook: mh.HookConfig, payload: dict[str, Any]) -> mh.HookConfig:
        prepared = await prepare(hook, payload)
        assert isinstance(prepared, mh.HookConfig)
        operation.invalidate("hooks_closed", closing_hooks=True)
        return prepared

    launch = AsyncMock()
    monkeypatch.setattr(manager, "_prepare_hook", withdraw)
    monkeypatch.setattr(manager._runner, "run_and_wait", launch)
    decision = await manager.fire(
        HookEvent.BEFORE_TOOL_CALL, {"tool": {"name": "demo", "args": {}}}, operation=operation
    )
    assert decision.invalidated
    launch.assert_not_awaited()


def test_rebuild_replaces_managed_hooks_and_keeps_native(tmp_path: Path) -> None:
    first = mh.merge_managed_hooks(_native(tmp_path), [(_compiled(), tmp_path, "g1")], str(tmp_path))
    assert (
        mh.merge_managed_hooks(_native(tmp_path), [(_compiled(), tmp_path, "g1")], str(tmp_path), active=first) is first
    )
    second = mh.merge_managed_hooks(first, [(_compiled(), tmp_path, "g2")], str(tmp_path), active=first)
    assert second is not None and second is not first
    assert [h.id for h in second.file.hooks] == ["acme/tools:hook/format", "native"]
    assert isinstance(second.file.hooks[0], mh.ManagedHookConfig)
    assert second.file.hooks[0].managed is not None
    assert second.file.hooks[0].managed.grant_id == "g2"

    emptied = mh.merge_managed_hooks(second, [], str(tmp_path))
    assert emptied is not None
    assert [h.id for h in emptied.file.hooks] == ["native"]
    assert mh.merge_managed_hooks(None, [], str(tmp_path)) is None
    only_managed = mh.merge_managed_hooks(None, [(_compiled(), tmp_path, "g1")], str(tmp_path))
    empty = mh.merge_managed_hooks(only_managed, [], str(tmp_path))
    assert empty is not None and empty.file.hooks == []


def test_merge_orders_workdir_native_workdir_user_managed_user_native(tmp_path: Path) -> None:
    def native(hook_id: str) -> HooksFile:
        hook = mh.HookConfig(id=hook_id, event=HookEvent.BEFORE_TOOL_CALL, run=mh.HookRun(type="shell", shell="true"))
        return HooksFile(hooks=[hook], source=hook_id)

    file = merge_hooks_files(native("wd"), native("user"))
    manager = HookManager(file=file, hooks_dir=tmp_path / "hooks")
    user = {**_compiled(), "id": "acme/tools:u", "scope": "user"}
    workdir = {**_compiled(), "id": "acme/tools:w", "scope": "workdir"}
    merged = mh.merge_managed_hooks(manager, [(user, tmp_path, "g1"), (workdir, tmp_path, "g2")], str(tmp_path))
    assert merged is not None
    assert [h.id for h in merged.file.hooks] == ["wd", workdir["id"], user["id"], "user"]


def test_inherited_hook_blocks_until_workdir_reconfirms(tmp_path: Path) -> None:
    from chrys.foundation.platform import get_platform
    from chrys.service.plugins.plan import apply_plan, plan_configure, plan_enable, plan_install
    from chrys.service.plugins.runtime import read_catalog

    bundle = tmp_path / "package"
    bundle.mkdir()
    (bundle / "icode.plugin.yaml").write_text(
        """plugin_api: 1
id: acme/format
version: 1.0.0
settings:
  strict: {type: boolean, default: false}
components:
  shortcut/check: {path: check.md}
  hook/format: {path: format.yaml, entry: format}
""",
        encoding="utf-8",
    )
    (bundle / "check.md").write_bytes(b"Check this.")
    (bundle / "format.yaml").write_bytes(HOOK_YAML)
    (bundle / "format.py").write_bytes(b"pass")
    directory = get_platform().config_dir
    pid = "acme/format"
    plan, source = plan_install(directory, str(bundle), scope="user", selected_roots=("shortcut/check",))
    apply_plan(directory, plan, fetched_source=source, confirm_digest=plan.plan_digest)
    plan = plan_configure(directory, pid, scope="workdir", primary_cwd=tmp_path, set_values={"strict": True})
    apply_plan(directory, plan, confirm_digest=plan.plan_digest)
    plan = plan_enable(directory, pid, scope="user", selected_roots=("shortcut/check", "hook/format"))
    apply_plan(directory, plan, confirm_digest=plan.plan_digest)
    assert "*" in read_catalog(tmp_path).blocked
    plan = plan_enable(directory, pid, scope="workdir", primary_cwd=tmp_path)
    apply_plan(directory, plan, confirm_digest=plan.plan_digest)
    catalog = read_catalog(tmp_path)
    assert catalog.hooks and not catalog.blocked


def test_selection_order_cannot_reorder_hooks() -> None:
    from chrys.service.plugins.bindings import Choices, compile_bindings
    from chrys.service.plugins.manifest import parse_package_manifest

    manifest = parse_package_manifest(
        {
            "icode.plugin.yaml": b"""plugin_api: 1
id: acme/hooks
version: 1.0.0
components:
  hook/b: {path: b.yaml, entry: b}
  hook/a: {path: a.yaml, entry: a}
""",
            "a.yaml": HOOK_YAML.replace(b"id: format", b"id: a"),
            "b.yaml": HOOK_YAML.replace(b"id: format", b"id: b"),
            "format.py": b"pass",
        }
    )
    graph = compile_bindings(manifest, "local", ("hook/a", "hook/b"), {}, Choices(), Choices())
    assert [node["component"] for node in graph["nodes"]] == ["hook/b", "hook/a"]


@pytest.mark.parametrize("change", ["mask", "mask_during_check", "replace_workdir", "replace_input"])
async def test_installed_hook_rechecks_authorization_before_each_run(
    tmp_path: Path, change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chrys.foundation.platform import get_platform
    from chrys.service.plugins.bindings import BindingEdit
    from chrys.service.plugins.plan import apply_plan, plan_configure, plan_disable, plan_install
    from chrys.service.plugins.runtime import read_catalog

    bundle = tmp_path / "package"
    bundle.mkdir()
    (bundle / "icode.plugin.yaml").write_text(
        """plugin_api: 1
id: acme/format
version: 1.0.0
inputs:
  rules: {type: path, kind: dir, optional: true}
components:
  hook/format: {path: format.yaml, entry: format}
bindings:
  hook/format:
    env: {RULES: {input: rules}}
""",
        encoding="utf-8",
    )
    (bundle / "format.yaml").write_bytes(HOOK_YAML)
    (bundle / "format.py").write_text(
        """import json,os
with open(os.environ["CHRYS_HOOK_RESULT"],"w",encoding="utf-8") as stream:
    json.dump({"action":"block","reason":"format required"},stream)
""",
        encoding="utf-8",
    )
    directory = get_platform().config_dir
    plan, source = plan_install(directory, str(bundle), scope="user", selected_roots=("hook/format",))
    apply_plan(directory, plan, fetched_source=source, confirm_digest=plan.plan_digest)
    rules = tmp_path / "rules"
    if change == "replace_input":
        rules.mkdir()
        edit = BindingEdit(inputs={"rules": str(rules)})
        configure = plan_configure(directory, "acme/format", scope="user", bindings=edit)
        apply_plan(directory, configure, confirm_digest=configure.plan_digest)
    work = tmp_path / "work"
    work.mkdir()
    manager = mh.merge_managed_hooks(None, read_catalog(work).hooks, str(work))
    assert manager is not None
    payload = {"tool": {"name": "demo", "args": {}}, "cwd": str(work)}
    first = await manager.fire(HookEvent.BEFORE_TOOL_CALL, payload)
    assert first.blocked and "format required" in first.block_reason
    if change in ("mask", "mask_during_check"):
        mask = plan_disable(directory, "acme/format", scope="workdir", primary_cwd=work)
        if change == "mask":
            apply_plan(directory, mask, confirm_digest=mask.plan_digest)
        else:
            digest = mh._digest

            def mask_while_hashing(path: Path) -> str:
                apply_plan(directory, mask, confirm_digest=mask.plan_digest)
                return digest(path)

            monkeypatch.setattr(mh, "_digest", mask_while_hashing)
    elif change == "replace_input":
        rules.rename(tmp_path / "old-rules")
        rules.mkdir()
    else:
        work.rename(tmp_path / "old-work")
        work.mkdir()
        # A fresh build can still inherit the user hook, but the old one cannot follow the path.
        assert read_catalog(work).hooks
    later = await manager.fire(HookEvent.BEFORE_TOOL_CALL, payload)
    assert later.blocked and "format required" not in later.block_reason
    if change != "replace_workdir":
        assert not read_catalog(work).hooks
