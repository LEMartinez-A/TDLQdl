# Hard unknot diagrams (Applebaum et al.)

These files come from the public bucket `gs://gdm-unknotting`, released with
T. Applebaum, S. Blackwell, A. Davies, T. Edlich, A. Juhász, M. Lackenby,
N. Tomašev and D. Zheng, *The unknotting number, hard unknot diagrams, and
reinforcement learning*, arXiv:2409.09032 (2024). The paper links the bucket.

The bucket's README says: "Copyright 2024 DeepMind Technologies Limited. ...
All other materials are licensed under the Creative Commons Attribution 4.0
International License (CC-BY)" (https://creativecommons.org/licenses/by/4.0/legalcode).
The files here are unchanged copies of that data, or a sample of its rows.

They were downloaded on 2026-11-18 by `unknots.py --fetch`.

- `very_hard_unknots.csv`: the whole file, "385 hard unknot diagram which
  survived many snappy simplify attempts".
  - 184 987 bytes, MD5 `94c2cea08a9c0b3d40a3b0bad07623c8`, which is the
    bucket's ETag. `--fetch` refuses a file that doesn't match.
  - One column, `pd_code`: a PD code in KnotInfo's convention, with edges from 1.
  - These are the 385 "very hard" unknots that Dranowski, Kabkov & Tubbenhauer
    (arXiv:2603.07955) evaluate on.
- `hard_unknots_sample_seed0.csv`: 1982 rows of `hard_unknots.csv`, the bucket's
  "2.6 million hard unknot diagrams" (1 004 183 257 bytes).
  - Its columns are `pd_code` and `offset`, the byte offset of the row in the
    original file.
  - The sample takes 20 byte offsets drawn by `random.Random("0:hard_unknots")`.
    From each one it keeps the first 100 whole lines that fit in the next
    65 536 bytes, read by HTTP range requests. The line cut by the offset is
    dropped.

The file `notebooks/data/very_hard_unknots_2.csv` in Dranowski's repo
(github.com/dtubbenhauer/unknotter) is **not** the same data, so don't use it
as the 385 unknots.
- Each of its diagrams is one of these with 1 to 5 crossings switched: the
  4-tuple is rotated by an odd number of places.
- 344 of its 385 diagrams have the invariants of a non-trivial knot.
