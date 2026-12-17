# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Build-local profile overlays and admission of managed agent, model and server bindings."""

from __future__ import annotations

import os
from copy import copy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chrys.foundation import guard
from chrys.foundation.models.plugins import BindingRef, canonical_sha256, path_safe_key
from chrys.foundation.platform import get_platform
from chrys.foundation.trajectory.fingerprint import fingerprint_json
from chrys.foundation.trajectory.keys import load_or_create_fingerprint_key
from chrys.service.plugins.bindings import consumer_name, model_target
from chrys.service.plugins.errors import PluginError
from chrys.service.plugins.managed_extensions import ManagedExtension
from chrys.service.plugins.resolver import (
    ManagedSkillEntry,
    ResolvedPluginView,
    admission_is_current,
    resolve_scope_view,
)
from chrys.service.plugins.state import load_state
from chrys.service.profiles.agents.loader import parse_agent_mapping, parse_mcp_server
from chrys.service.profiles.agents.registry import AgentProfileRegistry
from chrys.service.profiles.agents.schema import (
    AgentProfile,
    BoundAgentProfile,
    BoundMCPServer,
    ModelConfig,
    SubAgentRef,
)
from chrys.service.profiles.models.loader import parse_model_mapping
from chrys.service.profiles.models.registry import ModelProfileRegistry
from chrys.service.profiles.models.schema import BoundModelProfile, ModelProfile

if TYPE_CHECKING:
    from chrys.foundation.config.settings import Settings


@lru_cache(maxsize=1)
def _credential_key(config_dir: Path) -> bytes:
    # Loaded during off-thread preparation. Session continuation survives a process restart.
    with guard.host_storage():
        return load_or_create_fingerprint_key(config_dir)


def credential_snapshot(names: tuple[str, ...]) -> tuple[dict[str, str | None], str]:
    """Fingerprint exactly the values supplied to the client, without persisting them."""
    values = {name: os.environ.get(name) for name in sorted(set(names)) if name}
    if not values:
        return {}, canonical_sha256({})
    return values, fingerprint_json(_credential_key(get_platform().config_dir), "chrys.plugins.credentials", values)


def credential_stamp(names: tuple[str, ...]) -> str:
    return credential_snapshot(names)[1]


@dataclass(frozen=True)
class Selection:
    agent: str
    children: tuple[str, ...]
    models: tuple[str, ...]
    role: str = "chat"

    @property
    def consumers(self) -> list[str]:
        return [consumer_name(self.agent, child, role=self.role) for child in ("", *self.children)]


@dataclass(frozen=True)
class Admission:
    selection: Selection
    digest: str
    credentials: tuple[str, ...]
    stamp: str


@dataclass
class Catalog:
    agents: dict[str, AgentProfile] = field(default_factory=dict)
    models: dict[str, ModelProfile] = field(default_factory=dict)
    private_agents: dict[str, AgentProfile] = field(default_factory=dict)
    private_models: dict[str, ModelProfile] = field(default_factory=dict)
    extensions: dict[str, list[ManagedExtension]] = field(default_factory=dict)
    hooks: list[tuple[dict[str, Any], Path, str]] = field(default_factory=list)
    servers: dict[str, list[BoundMCPServer]] = field(default_factory=dict)
    identities: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    blocked: set[str] = field(default_factory=set)
    targets: dict[str, dict[str, str]] = field(default_factory=dict)
    model_refs: dict[str, dict[str, object]] = field(default_factory=dict)
    skills: tuple[ManagedSkillEntry, ...] = ()

    def publish(self, agents: AgentProfileRegistry | None, models: ModelProfileRegistry | None) -> None:
        if agents is not None:
            agents.managed = self.agents.copy()
        if models is not None:
            models.managed = self.models.copy()

    def check_models(self, settings: Settings) -> None:
        for selector in (settings.model_profile, settings.model_profile_override):
            if ":model/" in selector and selector not in self.models:
                raise ValueError("Selected managed model is unavailable. Select an authorized model.")

    def admission(self, selection: Selection) -> Admission:
        names = selection.consumers
        names.extend(selection.models)
        names.append("*")
        if self.blocked.intersection(names):
            raise ValueError("Managed plugin authorization is no longer valid. Re-enable the plugin and reload.")
        pins = [pin for name in names for _, pin in self.identities.get(name, ())]
        env = {
            ref["env"] for name in names for server in self.servers.get(name, ()) for ref in server.credentials.values()
        }
        env.update(value["env"] for node, _, _ in self.hooks for value in node["env"].values() if "env" in value)
        for mid in selection.models:
            model = self.models.get(mid) or self.private_models.get(mid)
            if isinstance(model, BoundModelProfile) and model.key_env:
                env.add(model.key_env)
        keys = tuple(sorted(env))
        return Admission(selection, canonical_sha256(pins) if pins else "", keys, credential_stamp(keys))


def catalog_from_view(view: ResolvedPluginView, *, workflow: bool = False) -> Catalog:
    catalog = Catalog(skills=view.skills)
    for item in view.plugins:
        act = item.activation
        if not act or item.status in ("inactive", "masked"):
            continue
        if item.status != "active":
            if any(r.startswith("hook/") for r in act.selected_roots):
                catalog.blocked.add("*")
            catalog.blocked.update(item.inherited_consumers)
            catalog.blocked.update(r["consumer"] for r in act.choices.mounts.values())
            catalog.blocked.update(consumer_name(f"{item.plugin_id}:{root}") for root in act.selected_roots)
            continue
        chat_only = set()
        for mount in item.bindings.get("mounts", {}).values():
            if workflow and mount["consumer"].startswith("chat:"):
                # An explicit chat attachment is not a dependency of the
                # agent's manifest, even if the agent itself is managed.
                agent_id = mount["consumer"].removeprefix(f"chat:{item.plugin_id}:")
                slots = item.manifest.bindings.get(agent_id, {}) if item.manifest else {}
                if not any(edge["ref"] == mount["ref"] for edge in slots.get(mount["slot"], ())):
                    chat_only.add((mount["consumer"], mount["ref"]))
                continue
            if mount.get("status") == "stale":
                catalog.blocked.add(mount["consumer"])
            elif not mount["consumer"].startswith(f"chat:{item.plugin_id}:agent/"):
                catalog.targets[mount["consumer"]] = mount
        manifest = item.manifest
        if not manifest:
            continue
        agents = {}
        for node, grant in zip(item.bindings["nodes"], item.binding_grants, strict=True):
            ref = grant.component_ref
            cid = ref.component_id
            route = ref.qualified_route
            comp = manifest.components[cid]
            path = grant.consumer_path
            consumer = node["consumer"]
            if (consumer, cid) in chat_only:
                continue
            identity = canonical_sha256([view.execution_scope, grant.to_dict()])
            root = not path.hops
            # The route is a selectable name. Saved model IDs and admission also identify the origin.
            target = path_safe_key(ref.to_dict(), prefix=f"{route}@") if root and comp.kind == "model" else consumer
            # A workflow node can explicitly override its agent's private model.
            if workflow and comp.kind == "model" and not root and path.hops[-1].slot == "model":
                target = f"{consumer}:{route}"
            catalog.identities.setdefault(target, []).append((route, identity))
            if comp.kind == "agent":
                raw = parse_agent_mapping(dict(comp.profile or {}), Path(comp.path))
                raw.id = path_safe_key(ref.to_dict(), prefix="agent_")
                raw.name = raw.display_name = route
                raw.sub_agent_only = raw.sub_agent_only or not root
                agent = BoundAgentProfile(**vars(raw), binding=identity)
                if native := node.get("model"):
                    agent.model = ModelConfig(native["native_id"])
                    catalog.model_refs[consumer] = native
                agents[consumer] = agent
                if root:
                    catalog.agents[route] = agent
                else:
                    catalog.private_agents[consumer] = agent
            elif comp.kind == "model":
                raw_model = parse_model_mapping(dict(comp.profile or {}), Path(comp.path))
                mid = target if root or path.hops[-1].slot == "models" else f"{consumer}:{route}"
                model = BoundModelProfile(
                    **vars(replace(raw_model, id=mid, name=route if root else mid)),
                    binding=identity,
                    key_env=node.get("api_key", {}).get("env", ""),
                )
                (catalog.models if root else catalog.private_models)[mid] = model
            elif comp.kind == "extension":
                catalog.extensions.setdefault(consumer, []).append(
                    ManagedExtension(
                        plugin_id=item.plugin_id,
                        origin=grant.origin,
                        revision=grant.revision,
                        tree=grant.tree_sha256,
                        component=cid,
                        path=comp.path,
                        binding=BindingRef(view.execution_scope, path).safe_key,
                        authorization=identity,
                        partition=path_safe_key(
                            [view.execution_scope, item.installation.data_domain, cid, comp.data_format]
                        ),
                        data_format=comp.data_format,
                        settings={k: item.effective_settings[k] for k in comp.settings if k in item.effective_settings},
                        inputs={k: item.bindings["pins"][k]["path"] for k in comp.inputs if k in item.bindings["pins"]},
                        exports=node["exports"],
                        optional=node["optional"],
                        uses_model=node["uses_model"],
                    )
                )
            elif comp.kind == "hook":
                scope = "workdir" if item.auth_scope == view.workdir_scope_key else "user"
                hook = {**node["hook"], "scope": scope, "execution_scope": view.execution_scope}
                catalog.hooks.append((hook, item.payload_dir, grant.grant_id))
            elif comp.kind == "mcp":
                data = dict(node["server"])
                refs = data.pop("env", {}) if data["transport"] == "stdio" else data.pop("headers", {})
                data["resolve_header_templates"] = False
                server = BoundMCPServer(
                    **vars(parse_mcp_server(data)),
                    binding=identity,
                    optional=node["optional"],
                    credentials=refs,
                    authorization="",
                )
                catalog.servers.setdefault(consumer, []).append(server)
        for node, grant in zip(item.bindings["nodes"], item.binding_grants, strict=True):
            cid = node["component"]
            consumer = node["consumer"]
            hops = grant.consumer_path.hops
            if hops and hops[-1].slot == "sub_agents":
                parent = agents[consumer.rsplit("/sub_agents:", 1)[0]]
                parent.sub_agents.agents.append(
                    SubAgentRef(
                        profile=grant.component_ref.qualified_route, tool_name=manifest.components[cid].local_id
                    )
                )
            elif hops and hops[-1].slot == "model":
                agents[consumer].model = ModelConfig(f"{consumer}:{grant.component_ref.qualified_route}")
    return catalog


def read_catalog(cwd: str | Path | None, *, workflow: bool = False) -> Catalog:
    directory = get_platform().config_dir
    with guard.host_storage():
        state = load_state(directory)
    if not state.persisted:
        return Catalog()
    scope = state.resolve_scope("workdir" if cwd else "user", cwd or None)
    view = resolve_scope_view(directory, state, scope.scope_key, bindings_only=not workflow, load_resources=workflow)
    if workflow and not admission_is_current(directory, state, str(cwd) if cwd else None, scope.scope_key):
        raise ValueError("Workflow plugin bindings changed. Preview the workflow again.")
    return catalog_from_view(view, workflow=workflow)


def restorable_agent(cwd: str, name: str, saved_id: str) -> AgentProfile | None:
    """Check the saved selection and its consumers without importing or connecting."""
    try:
        catalog = read_catalog(cwd)
        agent = catalog.agents.get(name)
        if agent is None or agent.sub_agent_only or (saved_id and agent.id != saved_id):
            return None
        children = tuple(child.profile for child in agent.sub_agents.agents)
        catalog.admission(Selection(name, children, ()))
        return agent
    except PluginError, OSError, ValueError:
        return None


def profile_catalog(cwd: str | Path | None) -> Catalog:
    """Only explicitly selected managed profiles require a readable catalog."""
    try:
        return read_catalog(cwd)
    except PluginError, OSError, ValueError:
        return Catalog()


def discover_profiles(
    cwd: str | Path | None, agents: AgentProfileRegistry | None, models: ModelProfileRegistry | None
) -> None:
    """Expose only selected roots. Private profiles exist solely on build copies."""
    profile_catalog(cwd).publish(agents, models)


def prepare_profiles(
    cwd: str,
    profile: AgentProfile,
    agents: AgentProfileRegistry | None,
    models: ModelProfileRegistry | None,
    settings: Settings,
    *,
    catalog: Catalog | None = None,
    agent_alias: str = "",
    node_model: ModelProfile | None = None,
) -> tuple[Catalog, Admission, AgentProfile, AgentProfileRegistry, ModelProfileRegistry]:
    from chrys.service.profiles.models.resolver import resolve_for_agent

    # Workflow nodes share a single admitted catalog. Only the selected node
    # model matters there, an unused workflow fallback can be unavailable.
    role = "workflow" if catalog is not None and not isinstance(profile, BoundAgentProfile) else "chat"
    if catalog is None:
        catalog = profile_catalog(cwd)
        catalog.check_models(settings)
        if ":agent/" in profile.name:
            selected = catalog.agents.get(profile.name)
            if not selected or selected.id != profile.id or selected.sub_agent_only:
                raise ValueError("The selected managed agent is unavailable. Select an authorized agent.")
            profile = selected
    agents = copy(agents) if agents else AgentProfileRegistry()
    models = copy(models) if models else ModelProfileRegistry()
    catalog.publish(agents, models)
    parent = agent_alias or profile.name

    def attach(agent: AgentProfile, consumer: str, *, explicit_model: bool = False) -> AgentProfile:
        mid = agent.model.profile_id if not explicit_model else ""
        if mid.startswith(f"{consumer}:") and mid in catalog.private_models:
            models.managed[mid] = catalog.private_models[mid]
        elif ":model/" in mid and mid not in catalog.models:
            raise ValueError("A bound model is unavailable.")
        if (target := catalog.targets.get(consumer)) and (
            target["profile"] != agent.id or target["parent"] != profile.id
        ):
            raise ValueError("The native agent changed. Review the attachment again.")
        if not explicit_model and (reference := catalog.model_refs.get(consumer)):
            selected_model = models.get(agent.model.profile_id)
            if not selected_model or any(v != reference[k] for k, v in model_target(selected_model).items()):
                raise ValueError("Reload the native model before using this binding.")
        servers = catalog.servers.get(consumer, ())
        if ext := catalog.extensions.get(consumer):
            base = agent if isinstance(agent, BoundAgentProfile) else BoundAgentProfile(**vars(agent), binding="")
            agent = replace(base, managed_extensions=tuple(ext))
        if not servers:
            return agent
        mounted = [
            replace(server, authorization=credential_stamp(tuple(r["env"] for r in server.credentials.values())))
            for server in servers
        ]
        return replace(agent, tools=replace(agent.tools, mcp=[*agent.tools.mcp, *mounted]))

    profile = attach(profile, consumer_name(parent, role=role), explicit_model=node_model is not None)
    children = []
    active = node_model or resolve_for_agent(models, settings, profile)
    if isinstance(active, BoundModelProfile):
        models.managed[active.id] = active
    used_models = [active.id]
    for ref in profile.sub_agents.agents:
        consumer = consumer_name(parent, ref.profile, role=role)
        sub = catalog.private_agents.get(consumer) if ":agent/" in ref.profile else agents.get(ref.profile)
        if not sub:
            if ":agent/" in ref.profile:
                raise ValueError("A bound sub-agent is unavailable.")
            continue
        if sub.acp is not None:
            continue
        children.append(ref.profile)
        adjusted = attach(sub, consumer)
        if adjusted is not sub or consumer in catalog.private_agents:
            agents.managed[ref.profile] = adjusted
        used_models.append(resolve_for_agent(models, settings, adjusted, fallback=active).id)
    admission = catalog.admission(Selection(parent, tuple(children), tuple(used_models), role))
    for mid in used_models:
        bound = models.managed.get(mid)
        if isinstance(bound, BoundModelProfile):
            models.managed[mid] = replace(bound, authorization=credential_stamp((bound.key_env,)))
    return catalog, admission, profile, agents, models
