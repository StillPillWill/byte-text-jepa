"""Reusable Google Drive v3 resumable checkpoint backup (reuses e:/qwen-rl Drive OAuth env vars).

Required environment variables (never committed to repo):
    RL_DRIVE_CLIENT_ID
    RL_DRIVE_CLIENT_SECRET
    RL_DRIVE_REFRESH_TOKEN
    JEPA_DRIVE_FOLDER        (or pass --folder FOLDER_ID)

Usage:
    python3 gdrive_backup.py --file checkpoints/jepa_step1000.bin [--folder FOLDER_ID]
"""
import argparse
import os
import secrets
import sys
import time
from pathlib import Path

import requests

CHUNK = 64 << 20  # 64 MiB resumable upload chunks (exact qwen-rl convention)
API = "https://www.googleapis.com"
TOKEN_URI = "https://oauth2.googleapis.com/token"


class DriveUploader:
    def __init__(self, folder_id: str) -> None:
        self.folder_id = folder_id
        self.client_id = os.environ.get("RL_DRIVE_CLIENT_ID", "")
        self.client_secret = os.environ.get("RL_DRIVE_CLIENT_SECRET", "")
        self.refresh_token = os.environ.get("RL_DRIVE_REFRESH_TOKEN", "")
        if not (self.client_id and self.client_secret and self.refresh_token):
            raise RuntimeError(
                "Missing Drive OAuth env vars: RL_DRIVE_CLIENT_ID, RL_DRIVE_CLIENT_SECRET, RL_DRIVE_REFRESH_TOKEN"
            )
        self.http = requests.Session()
        self._token = None
        self._expires = 0.0

    def _auth(self) -> dict:
        if self._token is None or time.time() > self._expires - 60:
            r = self.http.post(
                TOKEN_URI,
                data=dict(
                    client_id=self.client_id,
                    client_secret=self.client_secret,
                    refresh_token=self.refresh_token,
                    grant_type="refresh_token",
                ),
                timeout=60,
            )
            r.raise_for_status()
            j = r.json()
            self._token = j["access_token"]
            self._expires = time.time() + float(j.get("expires_in", 3600))
        return {"Authorization": f"Bearer {self._token}"}

    def _req(self, method: str, url: str, retries: int = 6, **kw):
        supplied = kw.pop("headers", {})
        for attempt in range(retries):
            r = self.http.request(
                method, url, headers=dict(supplied, **self._auth()), timeout=300, **kw
            )
            if r.status_code == 401:
                self._token = None
                continue
            if r.status_code in (403, 429, 500, 502, 503, 504) and attempt < retries - 1:
                if r.status_code == 403 and "rateLimit" not in r.text and "userRateLimit" not in r.text:
                    return r
                time.sleep(min(32, 2**attempt) * (0.5 + secrets.randbelow(1000) / 1000.0))
                continue
            return r
        return r

    @staticmethod
    def _q(s: str) -> str:
        return s.replace("\\", "\\\\").replace("'", "\\'")

    def _find_existing(self, name: str):
        q = f"'{self._q(self.folder_id)}' in parents and name = '{self._q(name)}' and trashed = false"
        r = self._req(
            "GET",
            f"{API}/drive/v3/files",
            params=dict(q=q, fields="files(id,name)", pageSize=10, spaces="drive"),
        )
        r.raise_for_status()
        return r.json().get("files", [])

    def upload_file(self, path: Path, remote_name: str = "") -> str:
        name = remote_name or path.name
        size = path.stat().st_size
        found = self._find_existing(name)
        if found:
            fid = found[0]["id"]
            init = self._req(
                "PATCH",
                f"{API}/upload/drive/v3/files/{fid}?uploadType=resumable",
                json={},
                headers={"X-Upload-Content-Length": str(size)},
            )
        else:
            init = self._req(
                "POST",
                f"{API}/upload/drive/v3/files?uploadType=resumable",
                json=dict(name=name, parents=[self.folder_id]),
                headers={"X-Upload-Content-Length": str(size)},
            )
        init.raise_for_status()
        loc = init.headers["Location"]

        done = 0
        with path.open("rb") as f:
            while True:
                f.seek(done)
                part = f.read(CHUNK)
                rng = f"bytes {done}-{done + len(part) - 1}/{size}" if size else "bytes */0"
                r = self._req("PUT", loc, data=part, headers={"Content-Range": rng})
                if r.status_code == 308:
                    got = r.headers.get("Range")
                    done = int(got.split("-")[1]) + 1 if got else 0
                    continue
                r.raise_for_status()
                return r.json()["id"]


def main() -> None:
    p = argparse.ArgumentParser(description="Upload checkpoint/artifact to Google Drive (qwen-rl OAuth)")
    p.add_argument("--file", type=str, required=True)
    p.add_argument("--folder", type=str, default=os.environ.get("JEPA_DRIVE_FOLDER", ""))
    p.add_argument("--name", type=str, default="")
    args = p.parse_args()

    if not args.folder:
        print("[gdrive_backup] JEPA_DRIVE_FOLDER not set — skipping upload", file=sys.stderr)
        return
    path = Path(args.file)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    t0 = time.perf_counter()
    uploader = DriveUploader(args.folder)
    fid = uploader.upload_file(path, remote_name=args.name)
    mb = path.stat().st_size / (1024 * 1024)
    dt = time.perf_counter() - t0
    print(f"[gdrive_backup] Uploaded {path.name} ({mb:.1f} MB) -> id={fid} in {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
