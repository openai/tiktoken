import io
import zipfile
from unittest.mock import Mock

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
