"""Reusable Google Drive v3 resumable checkpoint backup & restore (reuses e:/qwen-rl OAuth env vars).

Required environment variables (never committed to repo):
    RL_DRIVE_CLIENT_ID
    RL_DRIVE_CLIENT_SECRET
    RL_DRIVE_REFRESH_TOKEN
    JEPA_DRIVE_FOLDER        (or pass --folder FOLDER_ID)

Usage:
    Upload:   python3 gdrive_backup.py --file checkpoints_zig/jepa_step001000.bin --also-latest checkpoints_zig/jepa_latest.bin
    Download: python3 gdrive_backup.py --download jepa_latest.bin --out checkpoints_zig/jepa_latest.bin
    Verify:   python3 gdrive_backup.py --check
"""
import argparse
import os
import secrets
import sys
import time
from pathlib import Path

import requests

CHUNK = 64 << 20  # 64 MiB resumable chunks (exact qwen-rl convention)
API = "https://www.googleapis.com"
TOKEN_URI = "https://oauth2.googleapis.com/token"


class DriveSync:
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

    def find_existing(self, name: str):
        q = f"'{self._q(self.folder_id)}' in parents and name = '{self._q(name)}' and trashed = false"
        r = self._req(
            "GET",
            f"{API}/drive/v3/files",
            params=dict(q=q, fields="files(id,name,size)", pageSize=10, spaces="drive"),
        )
        r.raise_for_status()
        return r.json().get("files", [])

    def upload_file(self, path: Path, remote_name: str = "") -> str:
        name = remote_name or path.name
        size = path.stat().st_size
        found = self.find_existing(name)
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

    def download_file(self, remote_name: str, out_path: Path) -> bool:
        found = self.find_existing(remote_name)
        if not found:
            print(f"[gdrive_backup] Remote file not found: {remote_name}", file=sys.stderr)
            return False
        fid = found[0]["id"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + ".part")
        r = self._req("GET", f"{API}/drive/v3/files/{fid}?alt=media", stream=True)
        r.raise_for_status()
        written = 0
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=8 << 20):
                if chunk:
                    f.write(chunk)
                    written += len(chunk)
        tmp.replace(out_path)
        print(f"[gdrive_backup] Downloaded {remote_name} ({written / (1024*1024):.1f} MB) -> {out_path}", flush=True)
        return True


def prune_local_checkpoints(file_path: Path, keep: int = 3) -> None:
    if keep <= 0:
        return
    prefix = file_path.name.split("_step")[0] + "_step"
    siblings = sorted(file_path.parent.glob(f"{prefix}*.bin"))
    for old in siblings[:-keep]:
        try:
            old.unlink()
            print(f"[gdrive_backup] Pruned old local checkpoint: {old.name}", flush=True)
        except OSError:
            pass


def main() -> None:
    p = argparse.ArgumentParser(description="Upload/download checkpoints on Google Drive (qwen-rl OAuth)")
    p.add_argument("--file", type=str, default="")
    p.add_argument("--also-latest", type=str, default="")
    p.add_argument("--download", type=str, default="", help="Remote filename to download for resume")
    p.add_argument("--out", type=str, default="", help="Local output path for --download")
    p.add_argument("--folder", type=str, default=os.environ.get("JEPA_DRIVE_FOLDER", ""))
    p.add_argument("--name", type=str, default="")
    p.add_argument("--keep-local", type=int, default=3)
    p.add_argument("--check", action="store_true", help="Verify Drive OAuth and folder access")
    args = p.parse_args()

    if not args.folder:
        print("[gdrive_backup] JEPA_DRIVE_FOLDER not set — skipping Drive sync", file=sys.stderr)
        return

    sync = DriveSync(args.folder)
    if args.check:
        files = sync.find_existing("jepa_latest.bin")
        print(f"[gdrive_backup] OAuth OK! Folder={args.folder} | existing jepa_latest.bin={len(files)}", flush=True)
        return

    if args.download:
        out_p = Path(args.out or args.download)
        ok = sync.download_file(args.download, out_p)
        sys.exit(0 if ok else 1)

    if not args.file:
        raise ValueError("Pass --file, --download, or --check")

    path = Path(args.file)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    t0 = time.perf_counter()
    fid = sync.upload_file(path, remote_name=args.name)
    mb = path.stat().st_size / (1024 * 1024)
    print(f"[gdrive_backup] Uploaded {path.name} ({mb:.1f} MB) -> id={fid} in {time.perf_counter() - t0:.1f}s", flush=True)

    if args.also_latest and Path(args.also_latest).is_file():
        lp = Path(args.also_latest)
        sync.upload_file(lp, remote_name=lp.name)
        print(f"[gdrive_backup] Updated Drive pointer {lp.name}", flush=True)

    if "_step" in path.name:
        prune_local_checkpoints(path, keep=args.keep_local)


if __name__ == "__main__":
    main()
