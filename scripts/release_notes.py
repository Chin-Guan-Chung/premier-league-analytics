"""Work out the next version and its release notes from the commit messages since the last tag.

Commit messages follow "type: summary" (feat, fix, docs, test, refactor, build, ci, chore; "type!: summary" or a
"BREAKING CHANGE" line means a breaking change). The next version bumps the major number for a breaking
change, the minor for a feature and the patch otherwise. The automatic dashboard refreshes are left out.

Usage: python scripts/release_notes.py [auto|major|minor|patch]
Prints the new version, prepends its section to CHANGELOG.md and writes release_notes.md.
"""
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

PATTERN = re.compile(r"^(?P<type>[a-z]+)(?P<breaking>!)?: (?P<summary>.+)$")
SECTIONS = [("feat", "Features"), ("fix", "Fixes"), ("docs", "Documentation"),
            ("refactor", "Refactoring"), ("test", "Tests"), ("ci", "Automation"), ("build", "Build")]
SKIP = re.compile(r"^chore: refresh live season|^Merge ")


def parse_commit(message):
    """(type, breaking, summary) of one commit message, or None for messages that do not follow the format."""
    subject = message.strip().splitlines()[0] if message.strip() else ""
    match = PATTERN.match(subject)
    if not match or SKIP.match(subject):
        return None
    breaking = bool(match["breaking"]) or "BREAKING CHANGE" in message
    return match["type"], breaking, match["summary"]


def next_version(current, commits, bump="auto"):
    """Next semantic version after `current` ('1.2.3' or None for the first release)."""
    if current is None:
        return "1.0.0"
    major, minor, patch = (int(x) for x in current.lstrip("v").split("."))
    if bump == "auto":
        parsed = [c for c in commits if c]
        bump = "major" if any(b for _, b, _ in parsed) else "minor" if any(t == "feat" for t, _, _ in parsed) else "patch"
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def notes(version, commits, day):
    """Markdown section for one release, grouped by type."""
    parsed = [c for c in commits if c]
    lines = [f"## v{version} · {day}", ""]
    breaking = [s for _, b, s in parsed if b]
    if breaking:
        lines += ["### Breaking changes", ""] + [f"* {s}" for s in breaking] + [""]
    for kind, title in SECTIONS:
        items = [s for t, _, s in parsed if t == kind]
        if items:
            lines += [f"### {title}", ""] + [f"* {s}" for s in items] + [""]
    return "\n".join(lines)


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=False).stdout.strip()


def main(bump="auto"):
    last_tag = git("describe", "--tags", "--abbrev=0") or None
    span = f"{last_tag}..HEAD" if last_tag else "HEAD"
    messages = [m for m in git("log", "--no-merges", "--reverse", "--format=%B%x00", span).split("\x00") if m.strip()]
    commits = [parse_commit(m) for m in messages]
    version = next_version(last_tag, commits, bump)
    section = notes(version, commits, date.today().isoformat())
    changelog = Path("CHANGELOG.md")
    old = changelog.read_text(encoding="utf-8").split("\n", 2)[2] if changelog.exists() else ""
    changelog.write_text("# Changelog\n\n" + section + "\n" + old.lstrip("\n"), encoding="utf-8")
    Path("release_notes.md").write_text(section.split("\n", 2)[2], encoding="utf-8")
    print(version)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "auto")
