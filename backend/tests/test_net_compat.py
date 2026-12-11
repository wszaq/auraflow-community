"""idna-codec fallback: keeps outbound HTTPS (model downloads) alive on bundles where
``encodings.idna`` can't be imported. See auraflow/net_compat.py for the why."""
import codecs
import logging

from auraflow import net_compat


def test_search_returns_codec_for_idna_only() -> None:
    assert net_compat._ascii_idna_search("utf-8") is None
    assert net_compat._ascii_idna_search("ascii") is None

    info = net_compat._ascii_idna_search("idna")
    assert info is not None
    # For an ASCII host the fallback is byte-identical to the real IDNA codec.
    assert info.encode("huggingface.co")[0] == b"huggingface.co"
    assert info.decode(b"huggingface.co")[0] == "huggingface.co"


def test_inert_when_real_codec_present() -> None:
    # The test interpreter has a working encodings.idna; ensure_idna_codec must be a
    # harmless no-op and leave str.encode('idna') working.
    net_compat._installed = False
    try:
        net_compat.ensure_idna_codec()
        assert "huggingface.co".encode("idna") == b"huggingface.co"
    finally:
        net_compat._installed = False


def test_registers_fallback_and_warns_when_codec_missing(monkeypatch, caplog) -> None:
    # Simulate a damaged bundle by making the codec lookup fail, and stub register so the
    # process-global codec registry is not mutated by the test.
    registered: list = []
    monkeypatch.setattr(net_compat, "_installed", False)
    monkeypatch.setattr(
        net_compat.codecs, "lookup", lambda name: (_ for _ in ()).throw(LookupError("unknown encoding: idna"))
    )
    monkeypatch.setattr(net_compat.codecs, "register", registered.append)

    with caplog.at_level(logging.WARNING, logger="auraflow.net_compat"):
        net_compat.ensure_idna_codec()

    assert net_compat._ascii_idna_search in registered
    assert any("encodings.idna" in r.getMessage() for r in caplog.records)


def test_idempotent(monkeypatch) -> None:
    calls: list = []
    monkeypatch.setattr(net_compat, "_installed", False)
    monkeypatch.setattr(net_compat.codecs, "lookup", lambda name: calls.append(name))
    net_compat.ensure_idna_codec()
    net_compat.ensure_idna_codec()
    assert calls == ["idna"]  # second call short-circuits on the _installed guard


# Registering the fallback while the real codec is present must not break encoding: the
# real search function is registered first and still wins, so behaviour is unchanged.
def test_registering_fallback_is_harmless_alongside_real_codec() -> None:
    codecs.register(net_compat._ascii_idna_search)
    try:
        assert "example.com".encode("idna") == b"example.com"
    finally:
        codecs.unregister(net_compat._ascii_idna_search)
