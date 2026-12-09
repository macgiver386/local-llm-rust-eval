#!/bin/sh
# Raon-1-mini Q8_0 needs the vendor's llama.cpp fork (KRAFTON); it is not supported by mainline.
# Served standalone (outside the router) on the same two GPUs.
#
# - Flash attention OFF: with -fa on the V100 crashes with "unspecified launch failure".
# - Without FA the compute buffer grows (10.7 GB at 128k ctx), so: ctx 81920, ubatch 256 and the
#   experts of layers 1-19 moved to the M40.
# - Measured 45.7 t/s. The DFlash2 drafter made it slower (26-31 t/s, ~20% acceptance).
exec llama-server \
  -m Raon-1-mini-Q8_0.gguf \
  -ngl 99 -fa off -c 81920 -ub 256 \
  --split-mode layer --tensor-split 100,0 --main-gpu 0 \
  -ot 'blk\.([1-9]|1[0-9])\.ffn_.*_exps=CUDA1' \
  --temp 1.0 --top-p 0.95 --top-k 20 \
  --jinja -n 66560 --host 127.0.0.1 --port 8080
