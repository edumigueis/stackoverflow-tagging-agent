"""Build the extra (v2) dataset from a public mirror of the StackOverflow data dump.

Source: Hugging Face dataset `mikex86/stackoverflow-posts` (58 parquet shards of ~1M posts,
ordered by post id, so shards map to time periods). We read only the small columns we need
(no post bodies), keep questions that carry at least one supported tag, drop anything already
in the v1 data, and take a random sample per shard. Shards from different eras give the model
both old and recent vocabulary.

Output has the same long format as the v1 CSV: post_id, tag_name, title.

    python -m tagger.fetch_data                      # defaults: 6 shards x 2500 posts
    python -m tagger.fetch_data --per-shard 5000     # even more data
"""
import argparse

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from .config import EXTRA_DATA, SEED, TAGS, V1_DATA

REPO = "datasets/mikex86/stackoverflow-posts"
SHARD = REPO + "/stackoverflow-posts-{:05d}-of-00058.parquet"
DEFAULT_SHARDS = [4, 10, 20, 30, 40, 50]  # roughly 2010 ... 2021


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shards", type=int, nargs="+", default=DEFAULT_SHARDS)
    ap.add_argument("--per-shard", type=int, default=2500, help="posts sampled per shard")
    ap.add_argument("--out", default=str(EXTRA_DATA))
    args = ap.parse_args()

    fs = HfFileSystem()
    supported = set(TAGS)
    seen_v1 = set(pd.read_csv(V1_DATA)["post_id"])
    titles = set()
    parts = []
    for n in args.shards:
        print(f"reading shard {n} ...", flush=True)
        df = pq.ParquetFile(fs.open(SHARD.format(n))).read(
            columns=["Id", "PostTypeId", "Title", "Tags", "CreationDate"]).to_pandas()
        df = df[(df["PostTypeId"] == 1) & ~df["Id"].isin(seen_v1)]
        df["tags"] = df["Tags"].map(lambda ts: [t for t in ts if t in supported])
        df = df[df["tags"].map(len) > 0].drop_duplicates("Title")
        df = df[~df["Title"].isin(titles)]  # no repeated titles across shards
        df = df.sample(min(args.per_shard, len(df)), random_state=SEED)
        titles |= set(df["Title"])
        print(f"  {df['CreationDate'].min()[:10]} .. {df['CreationDate'].max()[:10]}: {len(df)} posts")
        parts.append(df)

    posts = pd.concat(parts)
    rows = [(r.Id, tag, r.Title) for r in posts.itertuples() for tag in r.tags]
    out = pd.DataFrame(rows, columns=["post_id", "tag_name", "title"])
    out.to_csv(args.out, index=False)
    print(f"saved {out['post_id'].nunique()} posts / {len(out)} rows to {args.out}")


if __name__ == "__main__":
    main()
