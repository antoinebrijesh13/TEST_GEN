import io

import pytest
import requests


def test_requests_requests_3368_models_chain_1_positive_v2():
    r = requests.Response()
    payload = b"streaming-payload"
    r.raw = io.BytesIO(payload)

    chunks = list(r.iter_content(2))

    assert chunks  # non-empty
    assert all(isinstance(c, (bytes, bytearray)) for c in chunks)
    assert all(1 <= len(c) <= 2 for c in chunks)
    assert b"".join(chunks) == payload
