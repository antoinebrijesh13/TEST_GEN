import pytest

from requests.utils import should_bypass_proxies


def test_requests_requests_4723_utils_chain_1_negative_v2(monkeypatch):
    # Ensure no_proxy is set (as in the benchmark) so the buggy path is exercised.
    monkeypatch.setenv(
        "no_proxy",
        "192.168.0.0/24,127.0.0.1,localhost.localdomain,172.16.1.1, google.com:6000",
    )
    monkeypatch.setenv(
        "NO_PROXY",
        "192.168.0.0/24,127.0.0.1,localhost.localdomain,172.16.1.1, google.com:6000",
    )

    # Distinct from the benchmark's exact URL, but still a file:// URL with no hostname.
    url = "file:///tmp/some/other/path"

    # Buggy versions raise TypeError; fixed versions should safely bypass proxies.
    assert should_bypass_proxies(url, no_proxy=None) is True
