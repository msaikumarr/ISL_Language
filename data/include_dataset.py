"""
INCLUDE (AI4Bharat) isolated-sign dataset: splits, download and landmark extraction.

INCLUDE has 263 Indian Sign Language words (about 4,300 videos), stored on
Zenodo as 44 zip files of about 1.3 GB each. INCLUDE-50 is the official
50-word subset (943 videos). The videos of a subset are spread over all the
zips, so instead of downloading whole zips this reads each zip's index and
fetches only the wanted videos with HTTP range requests (INCLUDE-50: about
10 GB instead of 57 GB).

Metadata (official train/val/test split) comes from the Hugging Face copy:
https://huggingface.co/datasets/ai4bharat/INCLUDE

Usage:
    python data/include_dataset.py --subset 50              # splits + download + landmarks
    python data/include_dataset.py --subset 50 --no-extract  # splits + download only
"""

import os
import re
import io
import sys
import json
import time
import zlib
import zipfile
import argparse
import urllib.request
import urllib.error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import get_config, Config, PROJECT_ROOT


ZENODO_RECORD = "https://zenodo.org/api/records/4010759"
METADATA_URL = ("https://huggingface.co/datasets/ai4bharat/INCLUDE/resolve/"
                "refs%2Fconvert%2Fparquet/default/{split}/0000.parquet")
SPLITS = ("train", "val", "test")


def include_dirs(config: Config, subset: int) -> Dict[str, str]:
    """Where INCLUDE videos, splits and features go (features follow the extraction settings)."""
    out = os.path.join(config.paths.output_dir, f"include{subset}")
    return {
        'videos': os.environ.get("ISL_INCLUDE_VIDEOS_DIR", os.path.join(PROJECT_ROOT, "dataset", "INCLUDE")),
        'output': out,
        'splits': os.path.join(out, "splits"),
        'features': os.path.join(out, os.path.basename(config.paths.features_dir)),
        'checkpoints': os.path.join(out, "checkpoints"),
        'logs': os.path.join(out, "logs"),
    }


def word_from_label(label: str) -> str:
    """'61. Father' -> 'Father'"""
    return re.sub(r'^\d+\.\s*', '', label).strip()


# --- splits ------------------------------------------------------------------

def build_splits(subset: int) -> Dict[str, List[Dict]]:
    """
    Official INCLUDE (subset=263) or INCLUDE-50 (subset=50) split.

    The metadata lists the full split and the INCLUDE-50 split in the same
    table (column include_50), repeats some videos and gives a few of them a
    wrong label, so videos are de-duplicated by path and labelled by their folder.
    """
    import pandas as pd

    splits, seen = {}, set()
    for split in SPLITS:
        with _urlopen(METADATA_URL.format(split=split)) as r:
            df = pd.read_parquet(io.BytesIO(r.read()))
        df = df[df['include_50'] == (subset == 50)]
        samples = []
        for path in df['video_path']:
            if path in seen:
                continue
            seen.add(path)
            category, label = path.split('/')[:2]
            samples.append({
                'sample_id': path,
                'video_relpath': path,
                'category': category,
                'word': word_from_label(label),
            })
        splits[split] = samples
    return splits


def save_splits(splits: Dict[str, List[Dict]], splits_dir: str):
    os.makedirs(splits_dir, exist_ok=True)
    for name, samples in splits.items():
        with open(os.path.join(splits_dir, f"{name}.json"), 'w', encoding='utf-8') as f:
            json.dump(samples, f, indent=1)


def load_splits(splits_dir: str) -> Dict[str, List[Dict]]:
    splits = {}
    for name in SPLITS:
        with open(os.path.join(splits_dir, f"{name}.json"), 'r', encoding='utf-8') as f:
            splits[name] = json.load(f)
    return splits


# --- remote zips ---------------------------------------------------------------

def _urlopen(request, attempts: int = 6):
    """urlopen with retries: Zenodo answers 429 when requests come too fast."""
    for attempt in range(attempts):
        try:
            return urllib.request.urlopen(request, timeout=120)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == attempts - 1 or (isinstance(e, urllib.error.HTTPError) and e.code not in (429, 500, 502, 503, 504)):
                raise
            time.sleep(min(60, 2 ** attempt * 3))


def _get_range(url: str, start: int, length: int):
    return _urlopen(urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}"}))


class RemoteFile(io.RawIOBase):
    """Read-only seekable view of a remote file, one range request per read."""

    def __init__(self, url: str, size: int):
        self.url, self.size, self.pos = url, size, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def readinto(self, buffer):
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        data = _get_range(self.url, self.pos, n).read()
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def zenodo_zip_files() -> List[Dict]:
    """[{'name', 'url', 'size'}] for the record's zip files."""
    with _urlopen(ZENODO_RECORD) as r:
        record = json.load(r)
    return [{'name': f['key'], 'url': f['links']['self'], 'size': f['size']}
            for f in record['files'] if f['key'].endswith('.zip')]


def build_zip_index(cache_path: str) -> Dict[str, Dict]:
    """
    Map every video path to where its bytes are: zip url, local header offset,
    compressed size, compression method and CRC. Cached, since it takes a few
    requests per zip.
    """
    if os.path.exists(cache_path):
        with open(cache_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    index = {}
    files = zenodo_zip_files()
    for i, zf in enumerate(files, 1):
        remote = io.BufferedReader(RemoteFile(zf['url'], zf['size']), buffer_size=1 << 16)
        with zipfile.ZipFile(remote) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                index[info.filename] = {
                    'url': zf['url'], 'header_offset': info.header_offset,
                    'compress_size': info.compress_size, 'file_size': info.file_size,
                    'compress_type': info.compress_type, 'crc': info.CRC,
                }
        print(f"  indexed {zf['name']} ({i}/{len(files)})")

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, 'w', encoding='utf-8') as f:
        json.dump(index, f)
    return index


def download_member(entry: Dict, out_path: str):
    """Fetch one zip member's compressed bytes in a single request and inflate them to out_path."""
    header = _get_range(entry['url'], entry['header_offset'], 30).read()
    if header[:4] != b'PK\x03\x04':
        raise IOError("bad local file header")
    name_len = int.from_bytes(header[26:28], 'little')
    extra_len = int.from_bytes(header[28:30], 'little')
    data_start = entry['header_offset'] + 30 + name_len + extra_len

    if entry['compress_type'] == zipfile.ZIP_DEFLATED:
        inflater = zlib.decompressobj(-15)
    elif entry['compress_type'] == zipfile.ZIP_STORED:
        inflater = None
    else:
        raise IOError(f"unsupported compression {entry['compress_type']}")

    tmp_path = out_path + ".part"
    crc = 0
    with _get_range(entry['url'], data_start, entry['compress_size']) as r, open(tmp_path, 'wb') as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            data = inflater.decompress(chunk) if inflater else chunk
            crc = zlib.crc32(data, crc)
            f.write(data)
        if inflater:
            data = inflater.flush()
            crc = zlib.crc32(data, crc)
            f.write(data)
    if crc != entry['crc'] or os.path.getsize(tmp_path) != entry['file_size']:
        os.remove(tmp_path)
        raise IOError("CRC/size mismatch")
    os.replace(tmp_path, out_path)


def download_videos(splits: Dict[str, List[Dict]], videos_dir: str, index_path: str, workers: int = 8):
    """Download every video in the splits that is not on disk yet (resumable)."""
    index = build_zip_index(index_path)
    jobs = []
    missing = []
    for sample in (s for samples in splits.values() for s in samples):
        entry = index.get(sample['video_relpath'])
        if entry is None:
            missing.append(sample['video_relpath'])
            continue
        out_path = os.path.join(videos_dir, *sample['video_relpath'].split('/'))
        if os.path.exists(out_path) and os.path.getsize(out_path) == entry['file_size']:
            continue
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        jobs.append((entry, out_path))
    if missing:
        print(f"Warning: {len(missing)} videos are not in any Zenodo zip, e.g. {missing[:3]}")

    total_gb = sum(e['compress_size'] for e, _ in jobs) / 1e9
    print(f"Downloading {len(jobs)} videos ({total_gb:.1f} GB) to {videos_dir}")
    failed = []
    done = 0
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(download_member, e, p): p for e, p in jobs}
        for future in as_completed(futures):
            done += 1
            try:
                future.result()
            except Exception as e:
                failed.append((futures[future], str(e)))
            if done % 50 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} downloaded, {len(failed)} failed")
    if failed:
        print(f"{len(failed)} downloads failed (re-run to retry), e.g. {failed[:3]}")
    return failed


# --- main ------------------------------------------------------------------------

def main(args):
    config = get_config()
    dirs = include_dirs(config, args.subset)

    if os.path.exists(os.path.join(dirs['splits'], "train.json")):
        splits = load_splits(dirs['splits'])
    else:
        splits = build_splits(args.subset)
        save_splits(splits, dirs['splits'])
    words = Counter(s['word'] for samples in splits.values() for s in samples)
    print(f"INCLUDE-{args.subset}: {len(words)} words, " +
          ", ".join(f"{k} {len(v)}" for k, v in splits.items()) + " videos")

    if not args.no_download:
        download_videos(splits, dirs['videos'], os.path.join(config.paths.output_dir, "include_zip_index.json"),
                        workers=args.download_workers)

    if not args.no_extract:
        from data.preprocessing import preprocess_dataset
        config.paths.videos_dir = dirs['videos']
        config.paths.features_dir = dirs['features']
        print(f"Extracting landmarks to {dirs['features']}")
        preprocess_dataset(config, splits, num_workers=args.workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="INCLUDE dataset: splits, download, landmark extraction")
    parser.add_argument('--subset', type=int, default=50, choices=[50, 263], help='INCLUDE-50 or full INCLUDE')
    parser.add_argument('--no-download', action='store_true', help='Skip downloading videos')
    parser.add_argument('--no-extract', action='store_true', help='Skip landmark extraction')
    parser.add_argument('--download_workers', type=int, default=8, help='Parallel downloads')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1),
                        help='Parallel landmark extraction processes')
    main(parser.parse_args())
