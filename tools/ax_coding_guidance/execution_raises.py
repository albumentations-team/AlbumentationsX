"""AXG030: errors are raised only during initialization, never while a pipeline runs.

The rule follows a static call graph over ``albumentations/``.

Entry points are the execution methods (``__call__``, ``sample_parameters``, ``get_params*``, ``apply*`` and
``_apply*``) of every transform and composition class and of the classes they inherit from, plus the handlers their
class bodies bind for dispatch.

From a reached function the graph follows every reference, not only calls, to:

* a package function or a module-level table of functions, including imported aliases;
* ``self``/``cls``/``super()`` members, including overrides in subclasses;
* ``ClassName.member``;
* ``other.member``, for every package method named ``member``, except the names in
  ``AMBIGUOUS_ATTRIBUTES``, which builtin containers, arrays and random generators also define.

Constructors are not followed: they are initialization. In a reached function every ``raise`` and ``assert`` is
reported, except a bare re-raise, ``raise NotImplementedError`` in a stub that does nothing else, and the contract
errors listed in ``raise_exemptions``.
"""

from __future__ import annotations

import ast
import copy
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass

from .diagnostics import Diagnostic
from .raise_exemptions import EXEMPTIONS
from .source_index import COMPOSE_ROOTS, TRANSFORM_ROOTS, ClassInfo, FileUnit, SourceIndex, dotted

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef

EXECUTION_ROOTS = TRANSFORM_ROOTS | COMPOSE_ROOTS
EXECUTION_METHODS = ("__call__", "sample_parameters")
EXECUTION_PREFIXES = ("get_params", "apply", "_apply")
AMBIGUOUS_ATTRIBUTES = frozenset({"flatten", "get", "random", "update"})


@dataclass(frozen=True)
class _Function:
    unit: FileUnit
    owner: ClassInfo | None
    node: FunctionNode | ast.expr


class _CallGraph:
    def __init__(self, index: SourceIndex) -> None:
        self.index = index
        self.modules = {index.module_name(unit.key): unit for unit in index.units}
        self.functions: dict[str, _Function] = {}
        self.methods: dict[str, list[str]] = {}
        self.subclasses: dict[str, list[ClassInfo]] = {}
        for module, unit in self.modules.items():
            for statement in unit.tree.body:
                self._add_module_member(module, unit, statement)
        for info in index.classes.values():
            for name, method in info.methods.items():
                node = _merged_property(info, name) if _is_accessor(method) else method
                qname = f"{info.qname}.{name}"
                self.functions[qname] = _Function(info.file, info, node)
                self.methods.setdefault(name, []).append(qname)
            for parent in index.ancestors(info):
                self.subclasses.setdefault(parent.qname, []).append(info)

    def _add_module_member(self, module: str, unit: FileUnit, statement: ast.stmt) -> None:
        if isinstance(statement, FunctionNode):
            self.functions[f"{module}.{statement.name}"] = _Function(unit, None, statement)
        elif isinstance(statement, ast.Assign | ast.AnnAssign) and statement.value is not None:
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    self.functions[f"{module}.{target.id}"] = _Function(unit, None, statement.value)

    def entry_points(self) -> list[str]:
        classes: dict[str, ClassInfo] = {}
        for info in self.index.classes.values():
            if info.name in EXECUTION_ROOTS or self.index.is_descendant(info, EXECUTION_ROOTS):
                for owner in (info, *self.index.ancestors(info)):
                    classes[owner.qname] = owner
        entries = {
            f"{qname}.{name}"
            for qname, info in classes.items()
            for name in info.methods
            if name in EXECUTION_METHODS or name.startswith(EXECUTION_PREFIXES)
        }
        for info in classes.values():
            entries.update(self._registered_handlers(info))
        return sorted(entries)

    def _registered_handlers(self, info: ClassInfo) -> Iterator[str]:
        """Yield the functions a class body binds for dispatch, by reference or by method name."""
        for statement in info.node.body:
            if not isinstance(statement, ast.Assign | ast.AnnAssign) or statement.value is None:
                continue
            yield from self._references(_Function(info.file, info, statement.value))
            for child in ast.walk(statement.value):
                if isinstance(child, ast.Constant) and isinstance(child.value, str) and child.value in info.methods:
                    yield f"{info.qname}.{child.value}"

    def reachable(self) -> dict[str, str | None]:
        """Map every reached function to the function that first referenced it."""
        parents: dict[str, str | None] = dict.fromkeys(self.entry_points())
        queue = deque(parents)
        while queue:
            current = queue.popleft()
            for target in self._references(self.functions[current]):
                if target not in parents and not target.endswith(".__init__"):
                    parents[target] = current
                    queue.append(target)
        return parents

    def _canonical(self, name: str, seen: set[str] | None = None) -> str:
        """Follow re-exports until ``name`` names a module, a package function or something outside the package."""
        seen = set() if seen is None else seen  # shared across star imports, which may form a cycle
        while name not in self.functions and name not in self.modules and name not in seen:
            seen.add(name)
            parent, _, attribute = name.rpartition(".")
            parent = self._canonical(parent) if parent else ""
            unit = self.modules.get(parent)
            if unit is None:
                break
            local = f"{parent}.{attribute}"
            if local in self.functions or local in self.modules:
                return local
            if attribute not in unit.aliases:
                starred = (self._canonical(f"{source}.{attribute}", seen) for source in reversed(unit.star_imports))
                return next((target for target in starred if target in self.functions), local)
            name = unit.aliases[attribute]
        return name

    def _members(self, info: ClassInfo, name: str) -> Iterator[str]:
        for owner in (info, *self.index.ancestors(info)):
            if name in owner.methods:
                yield f"{owner.qname}.{name}"
                break
        for subclass in self.subclasses.get(info.qname, ()):
            if name in subclass.methods:
                yield f"{subclass.qname}.{name}"

    def _references(self, function: _Function) -> Iterator[str]:
        node = function.node
        aliases = dict(function.unit.aliases)
        if isinstance(node, FunctionNode):
            for child in ast.walk(node):
                if isinstance(child, ast.ImportFrom):
                    base = self.index.import_base(function.unit.key, child)
                    aliases.update({item.asname or item.name: f"{base}.{item.name}" for item in child.names})
            roots: list[ast.AST] = [*node.body, *node.decorator_list, *node.args.defaults]
        else:
            roots = [node]
        module = self.index.module_name(function.unit.key)
        for root in roots:
            for child in ast.walk(root):
                if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                    local = f"{module}.{child.id}"
                    # A name that is neither local nor imported may come from a star import of this module.
                    target = local if local in self.functions else self._canonical(aliases.get(child.id, local))
                    if target in self.functions:
                        yield target
                elif isinstance(child, ast.Attribute) and isinstance(child.ctx, ast.Load):
                    yield from self._attribute_references(function, child, aliases)

    def _attribute_references(
        self,
        function: _Function,
        node: ast.Attribute,
        aliases: dict[str, str],
    ) -> Iterator[str]:
        receiver, name, owner = node.value, node.attr, function.owner
        if owner is not None and isinstance(receiver, ast.Name) and receiver.id in {"self", "cls"}:
            yield from self._members(owner, name)
            return
        if owner is not None and isinstance(receiver, ast.Call) and dotted(receiver.func) == "super":
            parent = next((item for item in self.index.ancestors(owner) if name in item.methods), None)
            if parent is not None:
                yield f"{parent.qname}.{name}"
            return
        head, _, rest = (dotted(node) or "").partition(".")
        if head in aliases:
            target = self._canonical(f"{aliases[head]}.{rest}")
            if target in self.functions:
                yield target
                return
            if not target.startswith("albumentations"):
                return
        if head and rest == name:
            info = self.index.classes.get(self.index.resolve_name(function.unit, head))
            if info is not None:
                yield from self._members(info, name)
                return
        if name not in AMBIGUOUS_ATTRIBUTES and not name.startswith("__"):
            yield from self.methods.get(name, ())


def _is_accessor(node: FunctionNode) -> bool:
    return any(dotted(item) in {f"{node.name}.setter", f"{node.name}.deleter"} for item in node.decorator_list)


def _merged_property(info: ClassInfo, name: str) -> FunctionNode:
    """Join a property's getter, setter and deleter: ``ClassInfo.methods`` keeps only the last definition."""
    definitions = [item for item in info.node.body if isinstance(item, FunctionNode) and item.name == name]
    merged = copy.copy(definitions[0])
    merged.body = [statement for definition in definitions for statement in definition.body]
    return merged


def _is_abstract_stub(node: FunctionNode) -> bool:
    body = node.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    if len(body) > 1 and all(isinstance(item, ast.Assign) for item in body[:-1]):
        body = body[-1:]
    if len(body) != 1 or not isinstance(body[0], ast.Raise) or body[0].exc is None:
        return False
    raised = body[0].exc.func if isinstance(body[0].exc, ast.Call) else body[0].exc
    return dotted(raised) == "NotImplementedError"


def _errors(node: FunctionNode) -> list[ast.Raise | ast.Assert]:
    if _is_abstract_stub(node):
        return []
    return sorted(
        (
            child
            for child in ast.walk(node)
            if isinstance(child, ast.Assert) or (isinstance(child, ast.Raise) and child.exc is not None)
        ),
        key=lambda child: (child.lineno, child.col_offset),
    )


def _chain(parents: dict[str, str | None], qname: str) -> str:
    chain = [qname]
    while (parent := parents[chain[-1]]) is not None:
        chain.append(parent)
    names = [".".join(item.split(".")[-2:]) for item in (chain[0], chain[-1])]
    return names[0] if len(chain) == 1 else f"{names[0]}, reached from {names[1]}"


def rule_execution_errors(index: SourceIndex) -> list[Diagnostic]:
    graph = _CallGraph(index)
    parents = graph.reachable()
    result: list[Diagnostic] = []
    matched: set[str] = set()
    for qname in parents:
        function = graph.functions[qname]
        if not isinstance(function.node, FunctionNode) or not function.unit.key.startswith("albumentations/"):
            continue
        errors = _errors(function.node)
        if not errors:
            continue
        name = qname.removeprefix("albumentations.")
        matched.add(name)
        exemption = EXEMPTIONS.get(name)
        if exemption is not None and exemption.count == len(errors):
            continue
        message = (
            "raises while a pipeline runs; validate in InitSchema or recover "
            f"(docs/contributing/coding_guidelines.md, Initialization-only validation). {_chain(parents, qname)}"
        )
        if exemption is not None:
            message = f"{message}. The exemption covers {exemption.count} statement(s), found {len(errors)}"
        result.extend(
            Diagnostic("AXG030", function.unit.key, error.lineno, error.col_offset + 1, qname, message)
            for error in errors
        )
    if index.complete:
        result.extend(
            Diagnostic("AXG030", "tools/ax_coding_guidance/raise_exemptions.py", 1, 1, name, "stale exemption")
            for name in EXEMPTIONS.keys() - matched
        )
    return result
