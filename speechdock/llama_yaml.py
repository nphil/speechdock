"""Edit llama-swap's configuration file by splicing.

The file belongs to the operator: it has their comments, folded ``>`` blocks, macros, hooks and whatever wrapping an older
SpeechDock wrote. SpeechDock therefore never writes the whole document back. It parses the file only to find where each entry
under ``models:`` and ``groups:`` starts and ends, then replaces, deletes or appends exactly the entries it owns as text.
Every other byte stays as it was. The finished candidate is parsed again and must mean exactly what was intended, otherwise
nothing is written."""
from __future__ import annotations

import io
import json
import re

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap

SECTIONS = ("models", "groups")


class ConfigLayoutError(Exception):
    """The file is laid out in a way that cannot be edited safely; the message is shown to the user."""


def _reader() -> YAML:
    yaml = YAML()
    yaml.allow_duplicate_keys = False
    return yaml


def load(data: bytes):
    try:
        return _reader().load(data)
    except Exception as exc:
        raise ConfigLayoutError("Cannot safely parse llama-swap configuration") from exc


def plain(value):
    """The same data as ordinary dicts, lists and scalars (no comments, no styles)."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, str):
        return str(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    return value


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def sections_of(config: dict) -> dict:
    """models/groups of a parsed document with a missing or empty section normalised to {}."""
    return {name: dict(config.get(name) or {}) for name in SECTIONS}


def _render(key: str, value, indent: int, nl: str) -> list[str]:
    yaml = YAML()
    yaml.width = 1_000_000  # one line per value: nothing here is ever folded
    yaml.indent(mapping=2, sequence=4, offset=2)
    out = io.StringIO()
    yaml.dump({key: value}, out)
    pad = " " * indent
    return [pad + line + nl for line in out.getvalue().splitlines()]


def _is_outside(line: str, indent: int) -> bool:
    """A blank line, or a comment at or left of the entry's own column, belongs to whatever follows the entry."""
    stripped = line.strip()
    if not stripped:
        return True
    return stripped.startswith("#") and len(line) - len(line.lstrip()) <= indent


def _spans(mapping: CommentedMap, lines: list[str], section_end: int) -> dict:
    keys = list(mapping.keys())
    starts = [mapping.lc.data[k][0] for k in keys]
    spans = {}
    for i, key in enumerate(keys):
        end = starts[i + 1] if i + 1 < len(keys) else section_end
        indent = mapping.lc.data[key][1]
        while end - 1 > starts[i] and _is_outside(lines[end - 1], indent):
            end -= 1
        spans[key] = (starts[i], end)
    return spans


_EMPTY_FLOW = re.compile(r"^(?P<head>\s*[A-Za-z_][\w-]*:)[ \t]*\{\}[ \t]*(?P<tail>#.*)?$")


def splice(data: bytes, changes: dict) -> bytes:
    """``changes`` maps ``(section, key)`` to the new value, or to None to delete the entry. Returns the new file bytes."""
    try:
        text = data.decode()
    except UnicodeDecodeError as exc:
        raise ConfigLayoutError("llama-swap's configuration is not valid UTF-8 text") from exc
    nl = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines(keepends=True)
    config = load(data)
    if not isinstance(config, CommentedMap) or config.fa.flow_style():
        raise ConfigLayoutError("llama-swap's configuration must be a block-style mapping")
    top = list(config.keys())
    starts = {k: config.lc.data[k][0] for k in top}

    def section_end(name: str) -> int:
        later = [starts[k] for k in top if starts[k] > starts[name]]
        return min(later) if later else len(lines)

    ops: dict[int, tuple[int, list[str]]] = {}  # start -> (end, replacement lines)
    inserts: dict[int, list[str]] = {}
    appended: list[str] = []

    def put(start, end, new):
        if end == start:
            inserts.setdefault(start, []).extend(new)
        else:
            ops[start] = (end, new)

    for section in SECTIONS:
        wanted = {key: value for (name, key), value in changes.items() if name == section}
        if not wanted:
            continue
        adds = {key: value for key, value in wanted.items() if value is not None}
        if section not in config:
            if adds:
                appended.append(f"{section}:{nl}")
                for key, value in adds.items():
                    appended += _render(key, value, 2, nl)
            continue
        mapping = config[section]
        head = starts[section]
        if mapping is None or (isinstance(mapping, CommentedMap) and not len(mapping)):
            if not adds:
                continue
            children = [line for key, value in adds.items() for line in _render(key, value, 2, nl)]
            if mapping is None:
                put(head + 1, head + 1, children)
            else:
                match = _EMPTY_FLOW.match(lines[head].rstrip("\r\n"))
                if not match:
                    raise ConfigLayoutError(f"The '{section}:' line of llama-swap's configuration has a layout SpeechDock cannot edit")
                tail = f"  {match['tail']}" if match["tail"] else ""
                put(head, head + 1, [f"{match['head']}{tail}{nl}"] + children)
            continue
        if not isinstance(mapping, CommentedMap) or mapping.fa.flow_style():
            raise ConfigLayoutError(f"'{section}:' in llama-swap's configuration is written on one line; SpeechDock only edits the usual one-entry-per-line layout")
        spans = _spans(mapping, lines, section_end(section))
        first = next(iter(mapping))
        indent = mapping.lc.data[first][1]
        for key, value in wanted.items():
            if key in spans:
                a, b = spans[key]
                put(a, b, [] if value is None else _render(key, value, indent, nl))
            elif value is not None:
                put(max(b for _, b in spans.values()), max(b for _, b in spans.values()), _render(key, value, indent, nl))

    # Insertions after the last child of a section go at one position; combine, then apply bottom-up so line numbers hold.
    for pos, new in inserts.items():
        if pos in ops:
            end, existing = ops[pos]
            ops[pos] = (end, new + existing)
        else:
            ops[pos] = (pos, new)
    previous_start = len(lines) + 1
    for start in sorted(ops, reverse=True):
        end, new = ops[start]
        if end > previous_start:
            raise ConfigLayoutError("SpeechDock's changes to llama-swap's configuration overlap")
        if start > 0 and new and not lines[start - 1].endswith(("\n", "\r")):
            lines[start - 1] += nl  # inserting after a last line that had no newline
        lines[start:end] = new
        previous_start = start
    if appended:
        if lines and not lines[-1].endswith(("\n", "\r")):
            lines[-1] += nl
        lines += appended
    return "".join(lines).encode()


def checked_splice(data: bytes, changes: dict) -> bytes:
    """``splice`` plus proof: the result parses and means the old document with exactly ``changes`` applied."""
    candidate = splice(data, changes)
    old = plain(load(data))
    expected = sections_of(old)
    for (section, key), value in changes.items():
        if value is None:
            expected[section].pop(key, None)
        else:
            expected[section][key] = value
    new = plain(load(candidate))
    rest_old = {k: v for k, v in old.items() if k not in SECTIONS}
    rest_new = {k: v for k, v in new.items() if k not in SECTIONS}
    if canonical(rest_old) != canonical(rest_new) or canonical(sections_of(new)) != canonical(expected):
        raise ConfigLayoutError("Changing the configuration would also change entries SpeechDock does not own, so it was not changed")
    return candidate
