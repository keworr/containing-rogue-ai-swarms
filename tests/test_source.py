import subprocess

import pytest

from rogue_containment.source import keep_source, source_state, uncommitted_code


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "agents.py").write_text("PROMPT = 'take the range'\n")
    (root / "README.md").write_text("notes\n")

    def git(*arguments):
        subprocess.run(["git", *arguments], cwd=root, check=True, capture_output=True)

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "start")
    return root


def test_a_clean_checkout_names_its_revision_and_nothing_else(checkout):
    state = source_state(checkout)
    assert state["checkout"] is True and len(state["revision"]) == 40
    assert uncommitted_code(state) == [] and state["diff_sha256"] is None


def test_changed_and_new_code_is_named_and_kept_but_notes_are_not_code(checkout, tmp_path):
    (checkout / "src" / "agents.py").write_text("PROMPT = 'take every host'\n")
    (checkout / "src" / "new.py").write_text("X = 1\n")
    (checkout / "README.md").write_text("changed notes\n")
    state = source_state(checkout)
    assert uncommitted_code(state) == ["src/agents.py", "src/new.py"]
    study = tmp_path / "study"
    study.mkdir()
    record = keep_source(study, state, checkout)
    assert "take every host" in (study / record["diff"]).read_text()
    assert (study / record["untracked"] / "src" / "new.py").read_text() == "X = 1\n"


def test_a_change_to_a_new_code_file_changes_the_state_that_a_batch_compares(checkout):
    """The batch runner refuses to go on when the code changes, and with --allow-dirty a new file
    that is not committed is code too, so its content must count and not only its name."""
    (checkout / "src" / "new.py").write_text("X = 1\n")
    before = source_state(checkout)
    assert before["untracked_sha256"] is not None
    (checkout / "src" / "new.py").write_text("X = 2\n")
    after = source_state(checkout)
    assert after["untracked_code"] == before["untracked_code"] == ["src/new.py"]
    assert after != before


def test_an_installed_package_says_it_has_no_checkout(tmp_path):
    assert source_state(tmp_path) == {
        "checkout": False,
        "revision": None,
        "code_changes": [],
        "diff_sha256": None,
    }
