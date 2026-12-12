"""Editing llama-swap's file must keep every byte SpeechDock does not own, whoever wrote the file."""
import io

import pytest
from ruamel.yaml import YAML

from speechdock import llama_yaml
from speechdock.llama_yaml import ConfigLayoutError, checked_splice, load, plain

LONG_CMD = ("/usr/local/bin/whisper-server --host 127.0.0.1 --port ${PORT} -m /models/ggml-large-v3-turbo-q8_0.bin "
            "--threads 8 --no-timestamps --language auto --inference-path /v1/audio/transcriptions --convert")

NEW_MODEL = {"name": "Breeze", "cmd": "sh -c 'exec /runtime/bin/python -m server --port ${PORT}'", "proxy": "http://127.0.0.1:${PORT}",
             "checkEndpoint": "/health", "ttl": 180, "metadata": {"speechdock_revision": "abc"}}
NEW_GROUP = {"swap": False, "exclusive": False, "persistent": False, "members": ["speechdock-breeze-tts-2"]}
NEW_MODEL_ID = "speechdock-breeze-tts-2"


def written_by_082(models, groups):
    """What 0.8.2 did: ruamel's ordinary writer for the whole document, with its default 80-column wrapping."""
    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.allow_duplicate_keys = False
    out = io.StringIO()
    yaml.dump({"models": models, "groups": groups}, out)
    return out.getvalue()


OWNER_FILE = """# Hand written by the owner
healthCheckTimeout: 300
logLevel: info

macros:
  srv: >
    /usr/local/bin/llama-server --host 127.0.0.1
    --port ${PORT} --jinja
  quiet: "--log-disable"

hooks:
  on_startup:
    preload:
      - chat-main

models:
  chat-main:
    cmd: |
      ${srv} -m /models/chat.gguf
      ${quiet}
    ttl: 600
    aliases: [chat]

  # the speech to text model I added myself
  whisper-small:
    cmd: >
      /usr/local/bin/whisper-server
      --port ${PORT} -m /models/small.bin
    proxy: "http://127.0.0.1:${PORT}"
    ttl:   180  # padded on purpose

# groups keep chat models from fighting over the card
groups:
  # the big models
  big:
    swap: true
    members:
      - chat-main
"""


def without_last(text, piece):
    i = text.rindex(piece)
    return text[:i] + text[i + len(piece):]


def lines_kept(before: str, after: str):
    """Every line of ``before`` still present, in order, in ``after``: nothing was reworded, only lines added or removed."""
    it = iter(after.splitlines(keepends=True))
    return all(line in it for line in before.splitlines(keepends=True))


def test_a_file_written_by_the_previous_release_keeps_its_wrapped_commands_when_a_model_is_added_and_removed():
    models = {"whisper-turbo": {"name": "Turbo", "cmd": LONG_CMD, "proxy": "http://127.0.0.1:${PORT}", "ttl": 180},
              "parakeet": {"name": "Parakeet", "cmd": LONG_CMD.replace("turbo-q8_0", "parakeet"), "ttl": 180}}
    groups = {"speechdock": {"swap": True, "exclusive": True, "persistent": False, "members": ["whisper-turbo", "parakeet"]}}
    original = written_by_082(models, groups)
    wrapped = [line for line in original.splitlines() if line.startswith("    ") and not line.lstrip().startswith(("name:", "cmd:", "proxy:", "ttl:"))]
    assert wrapped, "the fixture must contain a command the old writer wrapped over several lines"
    added = checked_splice(original.encode(), {("models", NEW_MODEL_ID): NEW_MODEL, ("groups", "speechdock-tts-breeze-tts-2"): NEW_GROUP}).decode()
    assert lines_kept(original, added)
    parsed = plain(load(added.encode()))
    assert parsed["models"][NEW_MODEL_ID] == NEW_MODEL and parsed["groups"]["speechdock-tts-breeze-tts-2"] == NEW_GROUP
    assert parsed["models"]["whisper-turbo"] == models["whisper-turbo"] and parsed["models"]["parakeet"] == models["parakeet"]
    removed = checked_splice(added.encode(), {("models", NEW_MODEL_ID): None, ("groups", "speechdock-tts-breeze-tts-2"): None}).decode()
    assert removed == original  # exactly the bytes the previous release wrote


def test_a_hand_styled_file_with_folded_blocks_comments_macros_and_hooks_is_edited_only_where_owned():
    original = OWNER_FILE
    added = checked_splice(original.encode(), {("models", NEW_MODEL_ID): NEW_MODEL, ("groups", "speechdock-tts-breeze-tts-2"): NEW_GROUP}).decode()
    assert lines_kept(original, added)
    # the new model lands after the owner's last model and before the comments that introduce groups
    assert added.index(f"  {NEW_MODEL_ID}:") < added.index("# groups keep chat models")
    assert added.index("  # the big models") < added.index("  speechdock-tts-breeze-tts-2:")
    parsed = plain(load(added.encode()))
    assert parsed["hooks"] == {"on_startup": {"preload": ["chat-main"]}} and "srv" in parsed["macros"]
    # an STT style entry and group as the real writer produces them
    stt = {"name": "Parakeet", "cmd": LONG_CMD, "ttl": 180}
    group = {"swap": True, "exclusive": True, "persistent": False, "members": ["parakeet"]}
    with_stt = checked_splice(added.encode(), {("models", "parakeet"): stt, ("groups", "speechdock"): group}).decode()
    assert lines_kept(added, with_stt)
    changed = checked_splice(with_stt.encode(), {("models", "parakeet"): {**stt, "ttl": 0}}).decode()
    assert plain(load(changed.encode()))["models"]["parakeet"]["ttl"] == 0
    assert lines_kept(without_last(with_stt, "    ttl: 180\n"), changed)  # only that one line differs
    back = checked_splice(with_stt.encode(), {("models", "parakeet"): None, ("groups", "speechdock"): None}).decode()
    assert back == added
    assert checked_splice(added.encode(), {("models", NEW_MODEL_ID): None, ("groups", "speechdock-tts-breeze-tts-2"): None}).decode() == original


def test_removing_the_last_entry_of_a_section_leaves_the_comments_that_follow_it():
    text = "models:\n  a:\n    cmd: x\n  mine:\n    cmd: y\n# about groups\ngroups:\n  g:\n    members: [a]\n"
    out = checked_splice(text.encode(), {("models", "mine"): None}).decode()
    assert out == "models:\n  a:\n    cmd: x\n# about groups\ngroups:\n  g:\n    members: [a]\n"


def test_a_missing_or_empty_section_is_created_and_a_file_without_a_final_newline_is_handled():
    base = "models:\n  a:\n    cmd: x"
    out = checked_splice(base.encode(), {("models", "m"): {"cmd": "y"}, ("groups", "speechdock-tts-m"): NEW_GROUP}).decode()
    assert out.startswith(base + "\n") and plain(load(out.encode()))["groups"]["speechdock-tts-m"] == NEW_GROUP
    flow = "models: {}\ngroups: {}\n"
    out = checked_splice(flow.encode(), {("models", "m"): {"cmd": "y"}, ("groups", "g"): {"members": ["m"]}}).decode()
    assert plain(load(out.encode())) == {"models": {"m": {"cmd": "y"}}, "groups": {"g": {"members": ["m"]}}}
    null = "models:\n  a:\n    cmd: x\ngroups:\n"
    out = checked_splice(null.encode(), {("groups", "g"): {"members": ["a"]}}).decode()
    assert out.startswith(null) and plain(load(out.encode()))["groups"] == {"g": {"members": ["a"]}}


def test_windows_line_endings_are_kept():
    text = "models:\r\n  a:\r\n    cmd: x\r\n"
    out = checked_splice(text.encode(), {("models", "m"): {"cmd": "y"}}).decode()
    assert out.startswith(text) and "\n" not in out.replace("\r\n", "")


@pytest.mark.parametrize("text", [
    "models: {a: {cmd: x}}\n",  # the whole section on one line
    "models:\n  a:\n    cmd: x\nmodels:\n  b:\n    cmd: y\n",  # duplicate key
    "- not\n- a mapping\n",
])
def test_layouts_that_cannot_be_edited_by_splicing_are_refused(text):
    with pytest.raises(ConfigLayoutError):
        checked_splice(text.encode(), {("models", "m"): {"cmd": "y"}})


def test_a_splice_that_would_change_the_meaning_of_the_file_is_refused(monkeypatch):
    text = "models:\n  a:\n    cmd: x\n"
    real = llama_yaml.splice
    monkeypatch.setattr(llama_yaml, "splice", lambda data, changes: real(data, changes).replace(b"cmd: x", b"cmd: z"))
    with pytest.raises(ConfigLayoutError):
        checked_splice(text.encode(), {("models", "m"): {"cmd": "y"}})
