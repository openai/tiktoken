import io
import json
import zipfile

import requests

from scripts import wheel_download


def test_download_artifacts_follows_next_page(tmp_path, monkeypatch):
    artifacts_url = "https://api.github.com/repos/example/project/actions/runs/123/artifacts"
    next_url = f"{artifacts_url}?page=2"
    archive_urls = [f"https://api.github.com/repos/example/project/actions/artifacts/{i}/zip" for i in range(31)]
    artifacts = [{"name": f"wheel-{i}", "archive_download_url": url} for i, url in enumerate(archive_urls)]

    def get(url, *, headers, stream=False):
        response = requests.Response()
        response.url = url
        response.status_code = 200
        response._content_consumed = True
        if url == artifacts_url:
            response.headers["Link"] = f'<{next_url}>; rel="next"'
            response._content = json.dumps({"total_count": 31, "artifacts": artifacts[:30]}).encode()
        elif url == next_url:
            response.headers["Link"] = f'<{artifacts_url}>; rel="prev"'
            response._content = json.dumps({"total_count": 31, "artifacts": artifacts[30:]}).encode()
        else:
            index = archive_urls.index(url)
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w") as zip_file:
                zip_file.writestr(f"wheel-{index}.whl", "test wheel")
            response._content = archive.getvalue()
        return response

    monkeypatch.setattr(wheel_download.requests, "get", get)
    wheel_download.download_artifacts("unused-token", "example", "project", "123", tmp_path)

    assert {path.name for path in tmp_path.iterdir()} == {f"wheel-{i}.whl" for i in range(31)}
