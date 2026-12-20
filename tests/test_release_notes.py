"""Release notes and version numbers from "type: summary" commit messages."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("release_notes", Path(__file__).parents[1] / "scripts" / "release_notes.py")
release_notes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release_notes)


def test_parse_commit():
    assert release_notes.parse_commit("feat: add a thing\n\nbody") == ("feat", False, "add a thing")
    assert release_notes.parse_commit("fix!: change the API") == ("fix", True, "change the API")
    assert release_notes.parse_commit("docs: x\n\nBREAKING CHANGE: y")[1] is True
    assert release_notes.parse_commit("chore: refresh live season after gameweek 15") is None
    assert release_notes.parse_commit("feat(scope): old style") is None
    assert release_notes.parse_commit("Update README.md") is None


def test_next_version():
    feat, fix, breaking = ("feat", False, "a"), ("fix", False, "b"), ("fix", True, "c")
    assert release_notes.next_version(None, [feat]) == "1.0.0"
    assert release_notes.next_version("v1.2.3", [fix]) == "1.2.4"
    assert release_notes.next_version("v1.2.3", [fix, feat]) == "1.3.0"
    assert release_notes.next_version("v1.2.3", [feat, breaking]) == "2.0.0"
    assert release_notes.next_version("v1.2.3", [feat], bump="patch") == "1.2.4"


def test_notes_group_by_type():
    commits = [("feat", False, "add X"), ("fix", False, "mend Y"), None, ("ci", False, "run Z"), ("feat", True, "drop W")]
    text = release_notes.notes("1.1.0", commits, "2026-12-20")
    assert text.startswith("## v1.1.0 · 2026-12-20")
    assert text.index("### Breaking changes") < text.index("### Features") < text.index("### Fixes") < text.index("### Automation")
    assert "* add X" in text and "* drop W" in text
