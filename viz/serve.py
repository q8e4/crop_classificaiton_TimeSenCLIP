#!/usr/bin/env python
"""Assemble the data files next to akmola.html and serve the folder.

The page loads its data with fetch(), which browsers refuse over file:// — so
double-clicking akmola.html can never work, whatever data is present. This
script puts the two files it wants beside it and serves them over HTTP.

    python viz/serve.py                 # http://localhost:8000/akmola.html
    python viz/serve.py --port 8080
    python viz/serve.py --no-serve      # just write the files

Inputs, produced by experiments/kazakhstan/export_viz.py:

    outputs/viz_data.json      ->  viz/fields.json     (classes, metrics, fields)
    outputs/viz_monthly.bin    ->  viz/monthly.txt     (base64; 12 months of RGB)

Both written files are gitignored: they are derived from field data that is not
published, and together they are ~7.6 MB.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "outputs")


def need(path: str, how: str) -> str:
    if not os.path.exists(path):
        sys.exit(
            f"missing {os.path.relpath(path, ROOT)}\n"
            f"  produce it with: {how}"
        )
    return path


def build() -> None:
    export = ("python experiments/kazakhstan/export_viz.py "
              "--pixels data/prepared/kz2025_pixels500.h5 "
              "--cache outputs/emb500.npy")

    src = need(os.path.join(OUT, "viz_data.json"), export)
    dst = os.path.join(HERE, "fields.json")
    if _stale(dst, src):
        shutil.copyfile(src, dst)
        print(f"fields.json   {os.path.getsize(dst) / 1e6:5.2f} MB  <- outputs/viz_data.json")
    else:
        print(f"fields.json   {os.path.getsize(dst) / 1e6:5.2f} MB  (up to date)")

    src = need(os.path.join(OUT, "viz_monthly.bin"), export)
    dst = os.path.join(HERE, "monthly.txt")
    if _stale(dst, src):
        with open(src, "rb") as fh:
            b64 = base64.b64encode(fh.read()).decode("ascii")
        with open(dst, "w") as fh:
            fh.write(b64)
        print(f"monthly.txt   {len(b64) / 1e6:5.2f} MB  <- outputs/viz_monthly.bin (base64)")
    else:
        print(f"monthly.txt   {os.path.getsize(dst) / 1e6:5.2f} MB  (up to date)")

    # The page inlines a small summary so its first frame is complete. It also
    # reads the summary out of fields.json when that file carries one, so a
    # rerun needs no hand-editing -- but report the numbers either way.
    with open(os.path.join(HERE, "fields.json")) as fh:
        doc = json.load(fh)
    m = doc.get("metrics")
    if m:
        print(f"\nfield macro-F1 {m['field_macro_f1']}   "
              f"accuracy {m['field_accuracy']}%   "
              f"pixel macro-F1 {m['pixel_macro_f1']}   "
              f"baseline {m['baseline_macro_f1']}")
        print(f"{len(doc['fields'])} fields, "
              f"{doc['protocol']['px_per_field']} px each, "
              f"{doc['protocol']['clusters']} clusters at "
              f"{doc['protocol']['grouping_km']} km")


def _stale(dst: str, src: str) -> bool:
    return (not os.path.exists(dst)
            or os.path.getmtime(dst) < os.path.getmtime(src))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-serve", action="store_true")
    args = ap.parse_args()

    build()
    if args.no_serve:
        print("\nfiles written; serve them with:  python viz/serve.py")
        return

    import functools
    import http.server
    import socketserver

    handler = functools.partial(http.server.SimpleHTTPRequestHandler,
                                directory=HERE)
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", args.port), handler) as httpd:
        print(f"\n  http://localhost:{args.port}/akmola.html")
        print("  ctrl-c to stop")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print()


if __name__ == "__main__":
    main()
