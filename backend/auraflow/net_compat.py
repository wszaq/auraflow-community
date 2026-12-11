"""Network-stack compatibility shims for packaged / relocatable Python builds.

CPython's ``ssl`` IDNA-encodes the SNI server name on *every* TLS handshake
(``SSLContext._encode_hostname`` → ``hostname.encode('idna')``), so all outbound HTTPS
depends on the lazily-imported ``encodings.idna`` codec — which in turn pulls in the
``unicodedata`` extension (``DLLs/unicodedata.pyd``). On a healthy interpreter that import
always succeeds. But on a trimmed or antivirus-damaged Windows bundle it can fail, and then
*every* HTTPS request dies with the cryptic ``LookupError: unknown encoding: idna``. That is
exactly what breaks model downloads (HuggingFace / GitHub / the OpenAI CDN) while loopback
HTTP to ``llama-server`` keeps working — because loopback HTTP never opens a TLS handshake.

Every host AuraFlow contacts is a plain-ASCII domain, so when the real codec is unavailable we
register an ASCII-only stand-in. For ASCII labels its output is byte-for-byte identical to the
real IDNA codec, so this is inert when the real codec is present (we don't touch it) and only
rescues the broken-bundle case. The substitution is logged so bug reports still surface it.
"""
from __future__ import annotations

import codecs
import logging

logger = logging.getLogger(__name__)

_installed = False


def _ascii_idna_search(name: str):
    """A ``codecs`` search function that provides an ASCII-only ``idna`` codec.

    Returns ``None`` for every other encoding so it never shadows utf-8 / ascii / etc.
    """
    if name != "idna":
        return None

    def encode(text: str, errors: str = "strict"):
        # Only ASCII hostnames ever reach us; refuse non-ASCII rather than emit a wrong
        # (non-punycode) result — a clear error beats a silently mis-encoded SNI name.
        return text.encode("ascii", errors), len(text)

    def decode(data, errors: str = "strict"):
        data = bytes(data)
        return data.decode("ascii", errors), len(data)

    return codecs.CodecInfo(name="idna", encode=encode, decode=decode)


def ensure_idna_codec() -> None:
    """Guarantee ``str.encode('idna')`` works so outbound HTTPS never dies with
    ``unknown encoding: idna``.

    Idempotent and cheap: a no-op when the real ``encodings.idna`` codec is importable
    (the overwhelmingly common case), which it leaves entirely untouched.
    """
    global _installed
    if _installed:
        return
    _installed = True
    try:
        codecs.lookup("idna")  # exercises the exact mechanism ssl uses
        return  # real codec present — leave it alone
    except LookupError as exc:
        codecs.register(_ascii_idna_search)
        logger.warning(
            "encodings.idna is unavailable (%s); registered an ASCII-only fallback so model "
            "downloads keep working. The bundled interpreter is likely trimmed or damaged — "
            "check antivirus quarantine of DLLs/unicodedata.pyd in the app's python-base.",
            exc,
        )
