import pytest

from interview_chatbot.auth import AuthError, get_user_store


def test_register_and_authenticate():
    store = get_user_store()
    profile = store.register("Alice", "secret123", "Alice Smith", "a@x.com", "Data Scientist")
    assert profile.username == "alice"  # normalised to lowercase
    assert profile.full_name == "Alice Smith"

    auth = store.authenticate("alice", "secret123")
    assert auth.email == "a@x.com"


def test_duplicate_registration_rejected():
    store = get_user_store()
    store.register("bob", "pw1234")
    with pytest.raises(AuthError):
        store.register("bob", "pw1234")


def test_wrong_password_rejected():
    store = get_user_store()
    store.register("carol", "pw1234")
    with pytest.raises(AuthError):
        store.authenticate("carol", "wrong")


def test_short_password_rejected():
    store = get_user_store()
    with pytest.raises(AuthError):
        store.register("dave", "ab")


def test_update_profile():
    store = get_user_store()
    store.register("erin", "pw1234")
    updated = store.update_profile("erin", target_role="ML Engineer")
    assert updated.target_role == "ML Engineer"


def test_password_not_stored_plaintext(tmp_path):
    store = get_user_store()
    store.register("frank", "supersecret")
    raw = store.path.read_text()
    assert "supersecret" not in raw
