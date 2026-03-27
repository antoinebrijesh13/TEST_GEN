import pytest

import requests


def test_requests_requests_3390_utils_chain_1_positive_v2():
    # Use PreparedRequest preparation to exercise header validation without
    # requiring network access.
    req = requests.Request(
        method="GET",
        url="http://example.com/",
        headers={"X-Test-Header": b"binary-value"},
    )

    prepared = req.prepare()

    # Header should be present and preserved as bytes.
    assert "X-Test-Header" in prepared.headers
    assert prepared.headers["X-Test-Header"] == b"binary-value"
