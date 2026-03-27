import io

import pytest
import requests


def test_requests_requests_3368_models_chain_1_negative_v2():
    r = requests.Response()
    r.raw = io.BytesIO(b"abcdef")

    # Creating the generator should not consume the stream.
    chunks = r.iter_content(chunk_size=None)
    assert r.raw.tell() == 0

    # Iterating should yield the entire content as a single chunk.
    assert list(chunks) == [b"abcdef"]
