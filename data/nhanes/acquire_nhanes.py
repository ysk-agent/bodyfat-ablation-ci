#!/usr/bin/env python3
"""Sequential acquisition of public NHANES files from CDC/NCHS only.

Scope (unit T01): demographics (DEMO), body measures (BMX), whole-body DXA
(DXX, 1999-2006 multiple-imputation release and 2011-2018), and
android/gynoid DXA (DXXAG, 2003-2006 and 2011-2018; VAT/SAT only in
2011-2018). Cycles without whole-body DXA (2007-2010, 2017-Mar 2020
pre-pandemic, Aug 2021-Aug 2023) contribute DEMO+BMX only.

Rules honoured here:
- Single external domain: wwwn.cdc.gov. Strictly sequential requests,
  one at a time, with a pause between files. No parallel fetching.
- httpx only (never urllib). Run via uv, e.g.:
    /home/hatch/.local/bin/uv run --no-project --offline --with httpx \
        python acquire_nhanes.py            # all files
    ... python acquire_nhanes.py --only DEMO_J
  (--offline only works if httpx is already in the uv cache; drop it on a
  machine where it is not. That affects package fetching, not NHANES.)
- Existing files are kept and hashed, not re-downloaded (use --force to
  re-download). A manifest.csv with URL, bytes, SHA-256, HTTP status and
  retrieval date is (re)written next to this script.
- No account, registration, or payment is required for these public-use
  files. Do not pool 2017-2018 with 2017-Mar 2020 pre-pandemic: the latter
  contains the former's participants (see INVENTORY.md).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import time
from datetime import date
from pathlib import Path

import httpx

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"

# (cycle label, start year used in URL path, [(file stem, kind), ...])
# URL pattern verified against CDC documentation pages, e.g.
#   .../Public/2017/DataFiles/DXXAG_J.htm  ->  .../DXXAG_J.XPT
#   .../Public/1999/DataFiles/BMX.htm      ->  .../BMX.XPT
# Pre-pandemic files use a P_ prefix and start year 2017 in the path.
CYCLES: list[tuple[str, int, list[tuple[str, str]]]] = [
    ("1999-2000", 1999, [("DEMO", "demo"), ("BMX", "bmx"), ("DXX", "dxa_mi")]),
    ("2001-2002", 2001, [("DEMO_B", "demo"), ("BMX_B", "bmx"), ("DXX_B", "dxa_mi")]),
    ("2003-2004", 2003, [("DEMO_C", "demo"), ("BMX_C", "bmx"),
                          ("DXX_C", "dxa_mi"), ("DXXAG_C", "dxa_ag")]),
    ("2005-2006", 2005, [("DEMO_D", "demo"), ("BMX_D", "bmx"),
                          ("DXX_D", "dxa_mi"), ("DXXAG_D", "dxa_ag")]),
    ("2007-2008", 2007, [("DEMO_E", "demo"), ("BMX_E", "bmx")]),
    ("2009-2010", 2009, [("DEMO_F", "demo"), ("BMX_F", "bmx")]),
    ("2011-2012", 2011, [("DEMO_G", "demo"), ("BMX_G", "bmx"),
                          ("DXX_G", "dxa"), ("DXXAG_G", "dxa_ag_vat")]),
    ("2013-2014", 2013, [("DEMO_H", "demo"), ("BMX_H", "bmx"),
                          ("DXX_H", "dxa"), ("DXXAG_H", "dxa_ag_vat")]),
    ("2015-2016", 2015, [("DEMO_I", "demo"), ("BMX_I", "bmx"),
                          ("DXX_I", "dxa"), ("DXXAG_I", "dxa_ag_vat")]),
    ("2017-2018", 2017, [("DEMO_J", "demo"), ("BMX_J", "bmx"),
                          ("DXX_J", "dxa"), ("DXXAG_J", "dxa_ag_vat")]),
    ("2017-2020pre", 2017, [("P_DEMO", "demo"), ("P_BMX", "bmx")]),
    ("2021-2023", 2021, [("DEMO_L", "demo"), ("BMX_L", "bmx")]),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*", default=None,
                    help="file stems to fetch, e.g. --only DEMO_J BMX_J")
    ap.add_argument("--force", action="store_true",
                    help="re-download even if the file already exists")
    ap.add_argument("--pause", type=float, default=1.0,
                    help="seconds between requests (default 1.0)")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    jobs = []
    for cycle, year, files in CYCLES:
        for stem, kind in files:
            if args.only and stem not in args.only:
                continue
            url = f"{BASE}/{year}/DataFiles/{stem}.XPT"
            jobs.append((cycle, stem, kind, url, RAW / f"{stem}.XPT"))

    rows: list[dict] = []
    failures = 0
    # Pass the proxy explicitly and disable trust_env: some environments set
    # a NO_PROXY value (e.g. bare IPv6 literals) that httpx cannot parse,
    # which would abort client construction before any request. The proxy
    # value itself is read from the environment and never printed.
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    # Honour SSL_CERT_FILE when set (httpx otherwise uses certifi and would
    # reject a TLS-intercepting egress proxy's CA). Verification stays on.
    ca = os.environ.get("SSL_CERT_FILE")
    verify: bool | str = ca if ca and Path(ca).exists() else True
    with httpx.Client(timeout=httpx.Timeout(60.0), follow_redirects=True,
                      trust_env=False, proxy=proxy, verify=verify,
                      headers={"User-Agent": "nhanes-t01-inventory/1.0"}) as client:
        for i, (cycle, stem, kind, url, dest) in enumerate(jobs):
            status = ""
            if dest.exists() and dest.stat().st_size > 0 and not args.force:
                status = "kept_existing"
                print(f"[{i+1}/{len(jobs)}] keep {dest.name} "
                      f"({dest.stat().st_size} bytes)")
            else:
                if i:
                    time.sleep(args.pause)
                print(f"[{i+1}/{len(jobs)}] GET {url}")
                try:
                    with client.stream("GET", url) as resp:
                        status = str(resp.status_code)
                        resp.raise_for_status()
                        tmp = dest.with_suffix(".XPT.part")
                        with tmp.open("wb") as fh:
                            for chunk in resp.iter_bytes(1 << 16):
                                fh.write(chunk)
                    # SAS transport files start with this header record.
                    head = tmp.read_bytes()[:20]
                    if not head.startswith(b"HEADER RECORD"):
                        tmp.unlink()
                        raise ValueError(f"unexpected content head: {head!r}")
                    tmp.replace(dest)
                except Exception as exc:  # record and continue sequentially
                    failures += 1
                    status = f"ERROR: {exc}"
                    print(f"  !! {status}", file=sys.stderr)
            rows.append({
                "cycle": cycle, "file": dest.name, "kind": kind, "url": url,
                "bytes": dest.stat().st_size if dest.exists() else "",
                "sha256": sha256(dest) if dest.exists() else "",
                "http_status_or_action": status,
                "retrieved_or_checked": date.today().isoformat(),
            })

    manifest = HERE / "manifest.csv"
    # Merge with any previous manifest so --only runs do not erase history.
    merged: dict[str, dict] = {}
    if manifest.exists():
        with manifest.open(newline="") as fh:
            for row in csv.DictReader(fh):
                merged[row["file"]] = row
    for row in rows:
        merged[row["file"]] = row
    fields = ["cycle", "file", "kind", "url", "bytes", "sha256",
              "http_status_or_action", "retrieved_or_checked"]
    with manifest.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in sorted(merged.values(), key=lambda r: (r["cycle"], r["file"])):
            writer.writerow({k: row.get(k, "") for k in fields})
    print(f"manifest: {manifest} ({len(merged)} files), failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
