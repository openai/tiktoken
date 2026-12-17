import io
import zipfile
from unittest.mock import Mock

import pytest
import requests

from scripts import wheel_download


def test_download_follows_next_link_on_empty_page(tmp_path, monkeypatch):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as wheel:
        wheel.writestr("example.whl", b"wheel contents")

    first_page = Mock(links={"next": {"url": "https://api.github.com/page2"}})
    first_page.json.return_value = {"artifacts": []}
    second_page = Mock(links={})
    second_page.json.return_value = {
        "artifacts": [{"name": "example", "archive_download_url": "https://api.github.com/archive"}]
    }
    download = Mock()
    download.iter_content.return_value = [archive.getvalue()]
    get = Mock(side_effect=[first_page, second_page, download])
    monkeypatch.setattr(wheel_download.requests, "get", get)

    wheel_download.download_artifacts("test", "owner", "repo", "123", tmp_path)

    assert [call.args[0] for call in get.call_args_list] == [
        "https://api.github.com/repos/owner/repo/actions/runs/123/artifacts",
        "https://api.github.com/page2",
        "https://api.github.com/archive",
    ]
    assert (tmp_path / "example.whl").read_bytes() == b"wheel contents"


def test_later_listing_failure_prevents_partial_download(tmp_path, monkeypatch):
    listing_url = "https://api.github.com/repos/owner/repo/actions/runs/123/artifacts"
    next_url = f"{listing_url}?page=2"
    archive_url = "https://api.github.com/archive"
    first_page = Mock(links={"next": {"url": next_url}})
    first_page.json.return_value = {
        "artifacts": [{"name": "example", "archive_download_url": archive_url}]
    }
    unavailable = requests.Response()
    unavailable.status_code = 503
    unavailable.url = next_url
    responses = {listing_url: first_page, next_url: unavailable}
    get = Mock(side_effect=lambda url, **kwargs: responses[url])
    monkeypatch.setattr(wheel_download.requests, "get", get)

    with pytest.raises(requests.HTTPError) as exc:
        wheel_download.download_artifacts("test", "owner", "repo", "123", tmp_path)

    assert exc.value.response.status_code == 503
    assert [call.args[0] for call in get.call_args_list] == [listing_url, next_url]
