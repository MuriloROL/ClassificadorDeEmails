from unittest.mock import patch

import pytest

import app as app_module


@pytest.fixture
def client():
    application = app_module.create_app()
    application.config.update(TESTING=True)
    return application.test_client()


def test_index_ok(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Classificador de Emails".encode() in resp.data


def test_trivial_message_is_spam_without_calling_llm(client):
    with patch("app.classify_email") as clf:
        resp = client.post("/processar", data={"email-text": "oi"})
        clf.assert_not_called()
    assert resp.status_code == 200
    assert "spam".encode() in resp.data.lower()


def test_api_uses_classifier(client):
    fake = {
        "categoria": "Suporte",
        "ranking": [("Suporte", 0.8), ("Spam", 0.2)],
        "produtividade": "Produtivo",
    }
    with patch("app.classify_email", return_value=fake):
        resp = client.post(
            "/api/processar",
            data={"email-text": "Estou com um problema grave no sistema, podem ajudar?"},
        )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["categoria"] == "Suporte"
    assert body["produtividade"] == "Produtivo"


def test_api_classifier_error_returns_502(client):
    from utils.classifier import ClassifierError
    with patch("app.classify_email", side_effect=ClassifierError("boom")):
        resp = client.post(
            "/api/processar",
            data={"email-text": "Mensagem longa o suficiente para não ser trivial e disparar a LLM."},
        )
    assert resp.status_code == 502
    assert "error" in resp.get_json()


def test_module_level_app_exists():
    from flask import Flask
    assert isinstance(app_module.app, Flask)
