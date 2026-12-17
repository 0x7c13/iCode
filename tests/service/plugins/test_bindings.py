# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Exercise the same package, grant, profile and connection boundaries as a chat build."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest

from chrys.app.cli import plugin
from chrys.foundation.config.settings import Settings
from chrys.foundation.models.plugins import USER_SCOPE_KEY
from chrys.foundation.platform import get_platform
from chrys.service.mcp.adapter import MCPAdapter
from chrys.service.mcp.cache import resolve_mcp_effective_config
from chrys.service.plugins.bindings import BindingEdit, Choices, compile_bindings, model_reference
from chrys.service.plugins.errors import ManifestError, PlanError
from chrys.service.plugins.manifest import parse_package_manifest
from chrys.service.plugins.plan import PlanDocument, apply_plan, plan_configure, plan_disable, plan_enable, plan_install
from chrys.service.plugins.resolver import resolve_effective_view, verify_managed_admission
from chrys.service.plugins.runtime import _credential_key, credential_snapshot, prepare_profiles, read_catalog
from chrys.service.plugins.state import load_state
from chrys.service.plugins.store import PluginStore
from chrys.service.profiles.agents.registry import AgentProfileRegistry, resolve_launch_profile
from chrys.service.profiles.agents.schema import BoundMCPServer, MCPServerConfig
from chrys.service.profiles.models.registry import ModelProfileRegistry
from chrys.service.profiles.models.schema import BoundModelProfile, ModelProfile
from chrys.service.session.persistence import agent_profile_context_fingerprint, model_profile_context_fingerprint

if TYPE_CHECKING:
    from pathlib import Path

_PID = "acme/review-kit"
_ATTACH = BindingEdit(consumer="Code", attach=("mcp=mcp/git",))
_MANIFEST = """\
plugin_api: 1
id: acme/review-kit
version: 1.0.0
inputs:
  token: {type: secret, env: REVIEW_GIT_TOKEN}
settings:
  timeout: {type: integer, default: 30}
components:
  mcp/git: {path: git.yaml}
  shortcut/summary: {path: summary.md, default_enabled: false}
  agent/reviewer: {path: reviewer.yaml}
  agent/helper: {path: helper.yaml, default_enabled: false}
  model/local: {path: local.yaml, default_enabled: false}
bindings:
  agent/reviewer:
    mcp: [{ref: mcp/git}]
    sub_agents: [{ref: agent/helper}]
  agent/helper:
    mcp: [{ref: mcp/git}]
    model: {ref: model/local}
  mcp/git:
    request_timeout: {setting: timeout}
    headers:
      Authorization: {input: token, prefix: "Bearer "}
"""


@pytest.fixture
def installed(tmp_path: Path) -> Path:
    return _install(tmp_path, _MANIFEST)


def _install(tmp_path: Path, manifest: str) -> Path:
    package = tmp_path / "package"
    package.mkdir()
    for name, content in {
        "icode.plugin.yaml": manifest,
        "summary.md": "Summarize the review.\n",
        "git.yaml": "name: git\ntransport: http\nurl: https://git.example.org/mcp\n",
        "reviewer.yaml": "name: Reviewer\ninstructions: Review the changes.\n",
        "helper.yaml": "name: Helper\ninstructions: Explain the changes.\n",
        "local.yaml": "name: Local\nprovider: mock\n",
    }.items():
        (package / name).write_text(content, encoding="utf-8")
    directory = get_platform().config_dir
    plan, source = plan_install(directory, str(package), scope="user", inactive=True)
    apply_plan(directory, plan, fetched_source=source, confirm_digest=plan.plan_digest)
    return directory


def _apply(directory: Path, plan: PlanDocument) -> None:
    apply_plan(directory, plan, confirm_digest=plan.plan_digest)


def test_project_mount_and_revocation(installed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "project"
    project.mkdir()
    secret = "{{literal-not-a-template}}"
    monkeypatch.setenv("REVIEW_GIT_TOKEN", secret)
    with pytest.raises(PlanError, match="Enable the user installation"):
        plan_configure(installed, _PID, scope="workdir", primary_cwd=project, bindings=_ATTACH)
    plan, source = plan_install(
        installed, str(tmp_path / "package"), scope="workdir", primary_cwd=project, inactive=True
    )
    apply_plan(installed, plan, fetched_source=source, confirm_digest=plan.plan_digest)
    plan = plan_configure(installed, _PID, scope="workdir", primary_cwd=project, bindings=_ATTACH)
    assert len(plan.grants_to_issue) == 1
    assert secret not in json.dumps(plan.to_dict())
    _apply(installed, plan)
    assert not read_catalog(tmp_path).servers
    assert not read_catalog(project).agents
    assert secret not in json.dumps(load_state(installed).to_dict())
    agents = AgentProfileRegistry()
    agents.load_builtins()
    code = agents.get("Code")
    assert code is not None
    catalog, admission, bound, *_ = prepare_profiles(str(project), code, agents, None, Settings())
    assert set(catalog.servers) == {"chat:Code"}
    assert bound.tools.mcp != code.tools.mcp
    server = bound.tools.mcp[-1]
    assert server.request_timeout == 30
    effective = resolve_mcp_effective_config(server)
    assert effective.http_headers == {"Authorization": f"Bearer {secret}"}
    assert not server.resolve_header_templates

    def admitted() -> bool:
        return verify_managed_admission(
            installed, str(project), skill_pins=None, shortcut_pin=None, admission=admission
        )

    assert admitted()
    monkeypatch.setenv("REVIEW_GIT_TOKEN", "rotated")
    assert not admitted()
    with pytest.raises(ValueError, match="credentials changed"):
        resolve_mcp_effective_config(server)
    monkeypatch.setenv("REVIEW_GIT_TOKEN", secret)
    assert admitted()
    (mid,) = resolve_effective_view(installed, project).plugins[0].bindings["mounts"]
    _apply(
        installed,
        plan_configure(installed, _PID, scope="workdir", primary_cwd=project, bindings=BindingEdit(detach=(mid,))),
    )
    assert not admitted()
    assert not read_catalog(project).servers
    assert resolve_effective_view(installed, project).plugins[0].status == "inactive"


async def test_only_enabled_servers_conflict_with_plugin_mounts(installed: Path, tmp_path: Path) -> None:
    _apply(installed, plan_configure(installed, _PID, scope="user", bindings=_ATTACH))
    agents = AgentProfileRegistry()
    agents.load_builtins()
    code = agents.get("Code")
    assert code is not None
    native = MCPServerConfig(name="git", transport="http", url="https://git.example.org", enabled=False)
    code.tools.mcp.append(native)
    _, _, bound, *_ = prepare_profiles(str(tmp_path), code, agents, None, Settings())
    adapter = MCPAdapter()
    with patch.object(adapter, "connect", new=AsyncMock(return_value=[])) as connect:
        await adapter.connect_all(bound.tools.mcp)
        (call,) = connect.await_args_list
        assert isinstance(call.args[0], BoundMCPServer)
        with pytest.raises(ValueError, match="Duplicate MCP server 'git'"):
            await adapter.connect_all([replace(native, enabled=True), bound.tools.mcp[-1]])
        connect.assert_awaited_once()


def test_last_local_detach_previews_resumed_user_mount(installed: Path, tmp_path: Path) -> None:
    _apply(installed, plan_configure(installed, _PID, scope="user", bindings=_ATTACH, set_values={"timeout": 45}))
    plan, source = plan_install(
        installed, str(tmp_path / "package"), scope="workdir", primary_cwd=tmp_path, inactive=True
    )
    apply_plan(installed, plan, fetched_source=source, confirm_digest=plan.plan_digest)
    _apply(installed, plan_configure(installed, _PID, scope="workdir", primary_cwd=tmp_path, bindings=_ATTACH))
    assert read_catalog(tmp_path).servers["chat:Code"][0].request_timeout == 30
    (mid,) = resolve_effective_view(installed, tmp_path).plugins[0].bindings["mounts"]
    detach = plan_configure(installed, _PID, scope="workdir", primary_cwd=tmp_path, bindings=BindingEdit(detach=(mid,)))
    assert any(d.code == "restore_user_inheritance" for d in detach.diagnostics)
    _apply(installed, detach)
    assert read_catalog(tmp_path).servers["chat:Code"][0].request_timeout == 45


@pytest.mark.parametrize("action", ["attach", "hide"])
def test_mount_edit_keeps_inherited_roots_with_pending_settings(installed: Path, tmp_path: Path, action: str) -> None:
    _apply(
        installed, plan_configure(installed, _PID, scope="workdir", primary_cwd=tmp_path, set_values={"timeout": 45})
    )
    _apply(installed, plan_enable(installed, _PID, scope="user", selected_roots=("shortcut/summary",)))
    edit = _ATTACH
    if action == "hide":
        _apply(installed, plan_configure(installed, _PID, scope="user", bindings=_ATTACH))
        (mid,) = resolve_effective_view(installed).plugins[0].bindings["mounts"]
        edit = BindingEdit(hide=(mid,))

    assert len(resolve_effective_view(installed, tmp_path).shortcuts) == 1
    _apply(installed, plan_configure(installed, _PID, scope="workdir", primary_cwd=tmp_path, bindings=edit))
    assert len(resolve_effective_view(installed, tmp_path).shortcuts) == 1
    servers = read_catalog(tmp_path).servers
    if action == "hide":
        assert not servers
    else:
        assert servers["chat:Code"][0].request_timeout == 45


def test_show_lists_inherited_agent_with_pending_inputs(
    installed: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pending = BindingEdit(inputs={"token": {"env": "PROJECT_TOKEN"}})
    _apply(installed, plan_configure(installed, _PID, scope="workdir", primary_cwd=tmp_path, bindings=pending))
    _apply(installed, plan_enable(installed, _PID, scope="user"))
    args = plugin.build_parser().parse_args(["show", _PID, "--workdir", str(tmp_path), "--json"])
    plugin._show_plugins(installed, args, as_json=True)
    consumer = f"chat:{_PID}:agent/reviewer"
    assert consumer in json.loads(capsys.readouterr().out)["consumers"]
    attach = replace(_ATTACH, consumer=consumer)
    _apply(installed, plan_configure(installed, _PID, scope="workdir", primary_cwd=tmp_path, bindings=attach))
    (server,) = read_catalog(tmp_path).servers[consumer]
    assert server.credentials["Authorization"]["env"] == "PROJECT_TOKEN"


def test_optional_input_only_invalidates_the_directory_that_uses_it(tmp_path: Path) -> None:
    directory = _install(tmp_path, _MANIFEST.replace("env: REVIEW_GIT_TOKEN", "optional: true"))
    _apply(directory, plan_enable(directory, _PID, scope="user", selected_roots=("shortcut/summary",)))
    _apply(directory, plan_configure(directory, _PID, scope="workdir", primary_cwd=tmp_path, bindings=_ATTACH))
    text = tmp_path / "text"
    text.mkdir()
    _apply(directory, plan_configure(directory, _PID, scope="workdir", primary_cwd=text, set_values={"timeout": 45}))
    user_pin = resolve_effective_view(directory).shortcuts[0].pin
    text_pin = resolve_effective_view(directory, text).shortcuts[0].pin
    mounted = resolve_effective_view(directory, tmp_path).plugins[0]

    for edit in (BindingEdit(clear=("token",)), BindingEdit(unset=("token",))):
        plan = plan_configure(directory, _PID, scope="user", bindings=edit)
        assert not plan.grants_to_revoke and not plan.grants_to_issue
        _apply(directory, plan)

    bind = BindingEdit(inputs={"token": {"env": "NEW_TOKEN"}})
    plan = plan_configure(directory, _PID, scope="user", bindings=bind)
    assert not plan.grants_to_issue
    assert set(plan.grants_to_revoke) == {g.grant_id for g in (*mounted.active_grants, *mounted.binding_grants)}
    _apply(directory, plan)
    assert resolve_effective_view(directory).shortcuts[0].pin == user_pin
    assert resolve_effective_view(directory, text).shortcuts[0].pin == text_pin
    assert resolve_effective_view(directory, tmp_path).plugins[0].status == "blocked"
    _apply(directory, plan_enable(directory, _PID, scope="workdir", primary_cwd=tmp_path))
    assert read_catalog(tmp_path).servers["chat:Code"][0].credentials["Authorization"]["env"] == "NEW_TOKEN"

    # A settings change rotates the parent grant. Only the directory masking that setting stays current.
    reset = BindingEdit(unset=("token",))
    _apply(directory, plan_configure(directory, _PID, scope="user", bindings=reset, set_values={"timeout": 60}))
    assert resolve_effective_view(directory, text).shortcuts[0].pin == text_pin
    assert resolve_effective_view(directory, tmp_path).plugins[0].status == "blocked"

    _apply(directory, plan_configure(directory, _PID, scope="user", bindings=_ATTACH))
    assert "chat:Code" in read_catalog(text).blocked


def test_explicit_default_input_preserves_user_and_workdir_grants(installed: Path, tmp_path: Path) -> None:
    _apply(installed, plan_enable(installed, _PID, scope="user", selected_roots=("shortcut/summary",)))
    _apply(installed, plan_configure(installed, _PID, scope="workdir", primary_cwd=tmp_path, bindings=_ATTACH))
    server = read_catalog(tmp_path).servers["chat:Code"][0]
    explicit = BindingEdit(inputs={"token": {"env": "REVIEW_GIT_TOKEN"}})
    for edit in (explicit, BindingEdit(unset=("token",))):
        plan = plan_configure(installed, _PID, scope="user", bindings=edit)
        assert not plan.grants_to_revoke and not plan.grants_to_issue
        _apply(installed, plan)
        assert load_state(installed).activations[USER_SCOPE_KEY][_PID].choices.inputs == edit.inputs
        assert read_catalog(tmp_path).servers["chat:Code"][0].binding == server.binding


@pytest.mark.parametrize(
    ("change", "expected_env"),
    [
        (BindingEdit(inputs={"token": {"env": "NEW_TOKEN"}}), "NEW_TOKEN"),
        (BindingEdit(unset=("token",)), "REVIEW_GIT_TOKEN"),
        (BindingEdit(clear=("token",)), None),
    ],
)
def test_user_input_used_only_by_workdir_mount_requires_reconfirmation(
    installed: Path, tmp_path: Path, change: BindingEdit, expected_env: str | None
) -> None:
    initial = BindingEdit(inputs={"token": {"env": "OLD_TOKEN"}})
    _apply(installed, plan_configure(installed, _PID, scope="user", bindings=initial))
    _apply(installed, plan_enable(installed, _PID, scope="user", selected_roots=("shortcut/summary",)))
    other = tmp_path / "other"
    other.mkdir()
    local = replace(_ATTACH, inputs={"token": {"env": "LOCAL_TOKEN"}})
    for project, edit in ((tmp_path, _ATTACH), (other, local)):
        _apply(installed, plan_configure(installed, _PID, scope="workdir", primary_cwd=project, bindings=edit))

    (inherited,) = resolve_effective_view(installed, tmp_path).plugins[0].binding_grants
    overridden = read_catalog(other).servers["chat:Code"][0]
    plan = plan_configure(installed, _PID, scope="user", bindings=change)
    assert inherited.grant_id in plan.grants_to_revoke
    _apply(installed, plan)

    assert read_catalog(other).servers["chat:Code"][0].binding == overridden.binding
    assert not read_catalog(tmp_path).servers
    assert resolve_effective_view(installed, tmp_path).plugins[0].status == "blocked"
    if expected_env is None:
        with pytest.raises(ManifestError, match="required input"):
            plan_enable(installed, _PID, scope="workdir", primary_cwd=tmp_path)
        _apply(installed, plan_disable(installed, _PID, scope="workdir", primary_cwd=tmp_path))
        recovery = BindingEdit(inputs={"token": {"env": "RECOVERY_TOKEN"}})
        _apply(installed, plan_configure(installed, _PID, scope="workdir", primary_cwd=tmp_path, bindings=recovery))
        assert not read_catalog(tmp_path).servers
        expected_env = "RECOVERY_TOKEN"
    _apply(installed, plan_enable(installed, _PID, scope="workdir", primary_cwd=tmp_path))
    renewed = read_catalog(tmp_path).servers["chat:Code"][0]
    assert renewed.credentials["Authorization"]["env"] == expected_env


def test_hidden_mount_is_distinct_from_explicit_disable(installed: Path, tmp_path: Path) -> None:
    _apply(installed, plan_configure(installed, _PID, scope="user", bindings=_ATTACH))
    (mid,) = resolve_effective_view(installed).plugins[0].bindings["mounts"]

    def change(edit: BindingEdit) -> None:
        _apply(installed, plan_configure(installed, _PID, scope="workdir", primary_cwd=tmp_path, bindings=edit))

    hide = BindingEdit(hide=(mid,))
    unhide = BindingEdit(unhide=(mid,))
    change(hide)
    assert not read_catalog(tmp_path).servers
    assert read_catalog(None).servers
    change(unhide)
    assert read_catalog(tmp_path).servers
    change(hide)
    _apply(installed, plan_disable(installed, _PID, scope="workdir", primary_cwd=tmp_path))
    change(unhide)
    assert not read_catalog(tmp_path).servers
    _apply(installed, plan_enable(installed, _PID, scope="workdir", primary_cwd=tmp_path))
    assert read_catalog(tmp_path).servers
    _apply(installed, plan_disable(installed, _PID, scope="user"))
    with pytest.raises(PlanError, match="active inherited"):
        change(hide)


def _hide_with_local_settings(installed: Path, tmp_path: Path) -> str:
    _apply(installed, plan_configure(installed, _PID, scope="user", bindings=_ATTACH))
    (mid,) = resolve_effective_view(installed).plugins[0].bindings["mounts"]
    hide = plan_configure(
        installed,
        _PID,
        scope="workdir",
        primary_cwd=tmp_path,
        bindings=BindingEdit(hide=(mid,)),
        set_values={"timeout": 45},
    )
    _apply(installed, hide)
    return mid


def test_hiding_last_mount_does_not_mask_new_inherited_servers(installed: Path, tmp_path: Path) -> None:
    _hide_with_local_settings(installed, tmp_path)
    assert resolve_effective_view(installed, tmp_path).plugins[0].status == "masked"
    assert not read_catalog(tmp_path).blocked
    _apply(installed, plan_configure(installed, _PID, scope="user", bindings=replace(_ATTACH, consumer="QA")))
    assert resolve_effective_view(installed, tmp_path).plugins[0].status == "blocked"
    assert read_catalog(tmp_path).blocked == {"chat:QA"}
    _apply(installed, plan_enable(installed, _PID, scope="workdir", primary_cwd=tmp_path))
    servers = read_catalog(tmp_path).servers
    assert set(servers) == {"chat:QA"}
    assert servers["chat:QA"][0].request_timeout == 45


def test_mount_after_hiding_last_server_keeps_new_user_roots(installed: Path, tmp_path: Path) -> None:
    _hide_with_local_settings(installed, tmp_path)
    _apply(installed, plan_enable(installed, _PID, scope="user", selected_roots=("shortcut/summary",)))
    assert resolve_effective_view(installed, tmp_path).plugins[0].status == "blocked"
    edit = replace(_ATTACH, consumer="QA")
    _apply(installed, plan_configure(installed, _PID, scope="workdir", primary_cwd=tmp_path, bindings=edit))
    assert len(resolve_effective_view(installed, tmp_path).shortcuts) == 1
    assert set(read_catalog(tmp_path).servers) == {"chat:QA"}


def test_unhide_with_local_settings_rechecks_parent(installed: Path, tmp_path: Path) -> None:
    mid = _hide_with_local_settings(installed, tmp_path)

    def resume() -> PlanDocument:
        return plan_configure(
            installed, _PID, scope="workdir", primary_cwd=tmp_path, bindings=BindingEdit(unhide=(mid,))
        )

    plan = resume()
    assert plan.grants_to_issue
    assert all(d.code != "settings_pending_enable" for d in plan.diagnostics)
    parent = load_state(installed).activations[USER_SCOPE_KEY][_PID]
    PluginStore(installed).blob_path(parent.config_digest).unlink()
    with pytest.raises(PlanError) as exc:
        resume()
    assert exc.value.code == "authorization_stale"


def test_unhide_reissues_grants_when_only_text_roots_changed(installed: Path, tmp_path: Path) -> None:
    mid = _hide_with_local_settings(installed, tmp_path)
    _apply(installed, plan_enable(installed, _PID, scope="user", selected_roots=("shortcut/summary",)))
    _apply(installed, plan_configure(installed, _PID, scope="user", bindings=BindingEdit(detach=(mid,))))
    # Text roots are not part of the MCP snapshot. The dormant directory has no grant to reuse.
    resume = plan_configure(installed, _PID, scope="workdir", primary_cwd=tmp_path, bindings=BindingEdit(unhide=(mid,)))
    assert len(resume.grants_to_issue) == 1
    _apply(installed, resume)
    assert len(resolve_effective_view(installed, tmp_path).shortcuts) == 1


def test_private_profiles_and_per_consumer_keys(
    installed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REVIEW_GIT_TOKEN", "token")
    _apply(installed, plan_enable(installed, _PID, scope="user"))
    reviewer = f"{_PID}:agent/reviewer"
    helper = f"{_PID}:agent/helper"
    catalog = read_catalog(tmp_path)
    assert set(catalog.agents) == {reviewer}
    assert not catalog.models
    selectable = AgentProfileRegistry()
    catalog.publish(selectable, None)
    assert resolve_launch_profile(selectable, reviewer) is catalog.agents[reviewer]
    assert resolve_launch_profile(selectable, "Missing") is None
    assert not selectable.list_profiles(include_managed=False)
    _, admission, main, agents, models = prepare_profiles(
        str(tmp_path), catalog.agents[reviewer], None, None, Settings()
    )
    assert agents and models
    sub = agents.get(helper)
    assert sub and sub.sub_agent_only
    assert isinstance(models.get(sub.model.profile_id), BoundModelProfile)
    assert admission.selection.children == (helper,)
    assert resolve_mcp_effective_config(main.tools.mcp[0]).key != resolve_mcp_effective_config(sub.tools.mcp[0]).key
    _apply(installed, plan_disable(installed, _PID, scope="user"))
    pending = plan_configure(installed, _PID, scope="user", bindings=_ATTACH)
    assert not pending.grants_to_issue
    _apply(installed, pending)
    assert not read_catalog(tmp_path).agents
    assert not read_catalog(tmp_path).servers
    _apply(installed, plan_enable(installed, _PID, scope="user"))
    renewed = read_catalog(tmp_path).agents
    assert set(renewed) == {reviewer}
    assert renewed[reviewer].id == catalog.agents[reviewer].id
    assert agent_profile_context_fingerprint(renewed[reviewer]) != agent_profile_context_fingerprint(
        catalog.agents[reviewer]
    )


def test_input_reference_and_idempotent_attach(installed: Path) -> None:
    with pytest.raises(ManifestError, match="environment reference"):
        plan_configure(installed, _PID, scope="user", bindings=BindingEdit(inputs={"token": "raw"}))
    _apply(installed, plan_configure(installed, _PID, scope="user", bindings=_ATTACH))
    assert plan_configure(installed, _PID, scope="user", bindings=_ATTACH).operation is None
    with pytest.raises(ManifestError, match="required input"):
        plan_configure(installed, _PID, scope="user", bindings=BindingEdit(clear=("token",)))
    assert read_catalog(None).servers


def test_child_uses_pinned_native_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    native = ModelProfile(id="review", name="Review", model_id="v1", base_url="https://models.example.org/v1")
    models = ModelProfileRegistry()
    models.register(native)
    monkeypatch.setattr("chrys.service.plugins.bindings.native_models", lambda: {native.id: native})
    package = tmp_path / "package"
    package.mkdir()
    (package / "icode.plugin.yaml").write_text(
        """\
plugin_api: 1
id: acme/review-kit
version: 1.0.0
inputs:
  review_model: {type: host_ref, kind: model}
components:
  agent/reviewer: {path: main.yaml}
  agent/helper: {path: helper.yaml, default_enabled: false}
bindings:
  agent/reviewer:
    sub_agents: [{ref: agent/helper}]
  agent/helper:
    model: {input: review_model}
""",
        encoding="utf-8",
    )
    (package / "main.yaml").write_text("name: Main\n", encoding="utf-8")
    (package / "helper.yaml").write_text("name: Helper\n", encoding="utf-8")
    directory = get_platform().config_dir
    plan, source = plan_install(directory, str(package), scope="user", inactive=True)
    apply_plan(directory, plan, fetched_source=source, confirm_digest=plan.plan_digest)
    change = BindingEdit(inputs={"review_model": model_reference(native)})
    _apply(directory, plan_configure(directory, _PID, scope="user", bindings=change))
    _apply(directory, plan_enable(directory, _PID, scope="user"))
    reviewer = read_catalog(tmp_path).agents[f"{_PID}:agent/reviewer"]
    _, admission, _, children, _ = prepare_profiles(str(tmp_path), reviewer, None, models, Settings())
    assert children
    child = children.get(f"{_PID}:agent/helper")
    assert child and child.model.profile_id == native.id
    assert admission.selection.models[-1] == native.id
    native = replace(native, base_url="https://new.example.org/v1")
    assert not verify_managed_admission(
        directory, str(tmp_path), skill_pins=None, shortcut_pin=None, admission=admission
    )


def test_skipped_optional_server_discards_its_resolved_requirements() -> None:
    manifest = parse_package_manifest(
        {
            "icode.plugin.yaml": b"""\
plugin_api: 1
id: acme/review-kit
version: 1.0.0
components:
  agent/reviewer: {path: reviewer.yaml}
  mcp/git: {path: git.yaml, requires: [model/local, model/future]}
  model/local: {path: local.yaml}
  model/future: {path: future.yaml, requires_features: [future-model]}
bindings:
  agent/reviewer:
    mcp: [{ref: mcp/git, optional: true}]
""",
            "reviewer.yaml": b"name: Reviewer\ninstructions: Review the changes.\n",
            "git.yaml": b"name: git\ntransport: http\nurl: https://git.example.org/mcp\n",
            "local.yaml": b"name: Local\nprovider: mock\n",
            "future.yaml": b"name: Future\nprovider: mock\n",
        }
    )
    graph = compile_bindings(manifest, "local", ("agent/reviewer",), {}, Choices(), Choices())
    assert [node["component"] for node in graph["nodes"]] == ["agent/reviewer"]
    assert len(graph["skipped"]) == 1
    assert "model/future" in graph["skipped"][0]


def test_model_continuation_tracks_only_bound_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    def fingerprint() -> str:
        env, stamp = credential_snapshot(("REVIEW_MODEL_TOKEN",))
        assert env["REVIEW_MODEL_TOKEN"]
        model = BoundModelProfile(
            id="acme/review-kit:model/review",
            name="Review",
            provider="openai",
            model_id="review",
            base_url="https://models.example.org/v1",
            binding="review-grant",
            key_env="REVIEW_MODEL_TOKEN",
            authorization=stamp,
        )
        return model_profile_context_fingerprint(model)

    monkeypatch.setenv("REVIEW_MODEL_TOKEN", "account-one")
    original = fingerprint()
    _credential_key.cache_clear()
    monkeypatch.setenv("OPENAI_PROJECT_ID", "unrelated")
    assert fingerprint() == original
    monkeypatch.setenv("REVIEW_MODEL_TOKEN", "account-two")
    assert fingerprint() != original
