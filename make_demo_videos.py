"""
Make demo "sentence" videos for the web app: INCLUDE test-split videos of a
few words, downloaded (only those videos) and joined one after another.
The app shows the videos in include<subset>/demo_videos as one-click examples.

Usage:
    python make_demo_videos.py                                   # default sentences
    python make_demo_videos.py --sentence "I | happy" --sentence "Father | Car | new"
"""

import os
import sys
import random
import argparse

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from data.include_dataset import include_dirs, load_splits, build_zip_index, download_member

DEFAULT_SENTENCES = [
    "I | happy",
    "Brother | Car | new",
    "Hello | Good Morning",
    "Father | Teacher | good",
    "you (plural) | Thank you",
]
WIDTH, HEIGHT, FPS = 1280, 720, 25


def main(args):
    config = get_config()
    dirs = include_dirs(config, args.subset)
    out_dir = os.path.join(dirs['output'], 'demo_videos')
    cache_dir = os.path.join(out_dir, 'clips')
    os.makedirs(cache_dir, exist_ok=True)

    by_word = {}
    for s in load_splits(dirs['splits'])['test']:
        by_word.setdefault(s['word'], []).append(s)
    index = build_zip_index(os.path.join(config.paths.output_dir, "include_zip_index.json"))
    rng = random.Random(args.seed)

    for sentence in args.sentence or DEFAULT_SENTENCES:
        words = [w.strip() for w in sentence.split("|") if w.strip()]
        unknown = [w for w in words if w not in by_word]
        if unknown:
            print(f"Skipping '{sentence}': no test video for {unknown}. Known words: {sorted(by_word)}")
            continue

        clips = []
        for w in words:
            sample = rng.choice(by_word[w])
            path = os.path.join(cache_dir, os.path.basename(sample['video_relpath']))
            if not os.path.exists(path):
                download_member(index[sample['video_relpath']], path)
            clips.append(path)

        name = "_".join(w.replace(" ", "-").replace("(", "").replace(")", "") for w in words) + ".mp4"
        out_path = os.path.join(out_dir, name)
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (WIDTH, HEIGHT))
        for path in clips:
            cap = cv2.VideoCapture(path)
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(cv2.resize(frame, (WIDTH, HEIGHT)))
            cap.release()
        writer.release()
        print(f"{sentence:<35} -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Join INCLUDE test videos into demo sentence videos")
    parser.add_argument('--subset', type=int, default=50, choices=[50, 263])
    parser.add_argument('--sentence', action='append', help='Words separated by "|"; can be repeated')
    parser.add_argument('--seed', type=int, default=0)
    main(parser.parse_args())
