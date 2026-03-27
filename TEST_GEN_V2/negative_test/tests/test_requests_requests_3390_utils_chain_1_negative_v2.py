import pytest
import requests
from requests.exceptions import InvalidHeader


def test_requests_requests_3390_utils_chain_1_negative_v2():
    # Use a URL that should never be reached: header validation happens during
    # request preparation, before any adapter/network activity.
    url = "http://example.invalid/"

    # Distinct from the benchmark's int/dict/list cases, but still non-str/bytes.
    headers = {"X-Test": object()}

    with pytest.raises(InvalidHeader):
        requests.get(url, headers=headers)
