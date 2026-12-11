from __future__ import annotations

import argparse
from pathlib import Path

import httpx

from tx_fraud.config import load_config


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"exists: {dest} ({dest.stat().st_size:,} bytes)")
        return dest

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        written = 0
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_bytes(chunk_size=chunk_size):
                f.write(chunk)
                written += len(chunk)
        if total and written != total:
            raise RuntimeError(f"incomplete download for {dest.name}: {written} != {total}")

    tmp_path.replace(dest)
    print(f"downloaded: {dest} ({dest.stat().st_size:,} bytes)")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download IEEE-CIS CSV files from HuggingFace")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    base_url = f"https://huggingface.co/datasets/{cfg.hf_repo}/resolve/main"
    for filename in (cfg.transaction_file, cfg.identity_file):
        download_file(f"{base_url}/{filename}", cfg.raw_dir / filename)


if __name__ == "__main__":
    main()
