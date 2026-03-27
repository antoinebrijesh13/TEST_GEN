import pytest

from requests.utils import should_bypass_proxies


def test_requests_requests_4723_utils_chain_1_positive_v2(monkeypatch):
    # Mirror the benchmark's environment-variable setup and parsing behavior.
    monkeypatch.setenv(
        "no_proxy",
        "192.168.0.0/24,127.0.0.1,localhost.localdomain,172.16.1.1, google.com:6000",
    )
    monkeypatch.setenv(
        "NO_PROXY",
        "192.168.0.0/24,127.0.0.1,localhost.localdomain,172.16.1.1, google.com:6000",
    )

    # Host+port entry should match and bypass proxies.
    assert should_bypass_proxies("http://google.com:6000/", no_proxy=None) is True
