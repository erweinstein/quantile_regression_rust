# tvpack.f (Alan Genz)

`tvpack.f` is Alan Genz's Fortran 77 file of functions for bivariate and trivariate normal and t probabilities
(TVTL, BVTL, BVND, STUDNT, PHID and support functions), described in

- Genz A (2004). Numerical computation of rectangular bivariate and trivariate normal and t probabilities.
  Statistics and Computing 14(3), 251-260.

It is kept here unmodified, as a reference for `src/normal.rs`, whose bivariate normal cdf (`Bvn`, `bvn_upper`,
`bvn_cdf`) translates BVND (lines 566-697). It is not compiled or called by anything in this repository, and it is
left out of the packaged crate.

## Where this copy comes from

Genz published the file at http://www.math.wsu.edu/faculty/genz/software/fort77/tvpack.f. On 1 December 2026 that
address, and the same path under http://www.math.wsu.edu/math/faculty/genz/, returned "page not found", so this
copy was taken that day from the Internet Archive's (Wayback Machine) snapshot of the first address made on
3 February 2023 (timestamp 20230203100757):

    https://web.archive.org/web/20230203100757/http://www.math.wsu.edu/faculty/genz/software/fort77/tvpack.f

It is byte-for-byte as retrieved, including trailing spaces:

    SHA-256  ee6d3899ffa66ae1b2ede50748bf34279c0b45a55a889fa419c0055cb8241b66
    699 lines, ASCII

The copies of tvpack.f redistributed in the R packages mvtnorm (1.5-0) and mnormt (2.1.2) are modified and do not
include Genz's notice; this one does.

## License

Genz's copyright notice and license are in the file itself, in the comments of the function TVTL (lines 105-128),
and are reproduced in `../../NOTICE.md`: "Copyright (C) 2013, Alan Genz, All rights reserved", with redistribution
in source and binary forms permitted on three conditions (keep the notice, conditions and disclaimer with source;
reproduce them with binaries; do not use the contributor's name to endorse or promote derived products). This file
is distributed under those terms, not under this repository's MIT OR Apache-2.0 license. Nothing here implies that
Genz endorses this repository.
