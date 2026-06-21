from app.services.retrieval import role_allows


def test_public_user_cannot_read_internal_docs():
    assert role_allows("public", "internal") is False


def test_public_user_can_read_public_docs():
    assert role_allows("public", "public") is True


def test_internal_user_can_read_everything():
    assert role_allows("internal", "internal") is True
    assert role_allows("internal", "public") is True
