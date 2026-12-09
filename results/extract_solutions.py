#!/usr/bin/env python3
"""Copy the final-round code of each scored run into results/solutions/<server_id>/<task>.rs.
Reads the raw transcripts (not published) from the directory given as argv[1]."""
import csv, pathlib, re, sys
HERE = pathlib.Path(__file__).resolve().parent
src = pathlib.Path(sys.argv[1])
for row in csv.DictReader(open(HERE / "summary.csv")):
    sid, task, n = row["server_id"], row["task"], int(row["rounds"])
    f = src / f"{sid.replace(':', '-')}_{task}_64k_r{n - 1}.md"
    content = f.read_text().split("\n=====\n", 1)[-1]
    blocks = re.findall(r"```rust\s*\n(.*?)```", content, re.S)
    if not blocks:
        print("no code:", f.name); continue
    out = HERE / "solutions" / sid.replace(":", "-") / f"{task}.rs"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(max(blocks, key=len))
