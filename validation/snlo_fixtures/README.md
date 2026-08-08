# SNLO benchmark fixtures

Benchmark oracle: **SNLO v80**, working copy at `C:\SNLO\` (see below).

## Why SNLO does not run from the repo directory

`newmix.exe` is a 1998 APL+Win program that **silently exits on launch** when
its working directory contains spaces or non-ASCII characters (Readme.txt
states spaces are unsupported; CJK characters are equally fatal). The repo
path `C:\Users\weii2\Desktop\新建文件夹\DiffTHG\SNLO` contains CJK characters;
verified: instant exit.

Therefore the whole SNLO directory is copied to `C:\SNLO\` and run there:

```bash
"C:\SNLO\newmix.exe" SNLO.w3 512m
```

(Working directory must be `C:\SNLO`. The SNLO shortcut in the Start menu
points to a nonexistent `C:\Users\weii2\Desktop\laser\SNLO` and is broken —
do not use it.)

SNLO writes all its `*.DAT` output files into `C:\SNLO\`; copy them back into
this directory for archival.

## Files

| File | SNLO feature | Purpose |
|---|---|---|
| `refind_lbo_principal_indices.json` | Ref. Ind. | Principal indices nx/ny/nz @ 1064/532/355 nm, Sellmeier arbitration (filled 2026-08-07) |
| `qmix_lbo_shg1064_typeI.json` | Qmix | Type I SHG 1064→532 phase-matching angle + d_eff (filled) |
| `qmix_lbo_sfg355_typeII.json` | Qmix | Type II SFG 1064+532→355 phase-matching angle + d_eff (filled) |
| `pwmixlp_lbo_shg1064.json` | PW-mix-LP | SHG efficiency curve (step-0 acceptance + first gate-2 benchmark; point 1 done, degeneracy factor locked) |
| `qmix_refind_raw.txt` | Ref. Ind. | Raw output of the user's 2026-08-07 run (archived 任务1.txt) |
| `qmix_phasematch_raw.txt` | Qmix | Raw output of the user's 2026-08-07 run (archived 任务2.txt) |
| `qmix_phasematch_lbo.json` | Qmix | Full parameter table for all four interactions (SHG/SFG × Type I/II), for cascade configuration trade-offs |

Arbitration result: SNLO's internal Sellmeier is confirmed to be the classic
Chen/Castech-family coefficients (8 points matching <6e-7), implemented as the
`"snlo"` set in `lbo.py` and made the default. The phase-matching angles
11.6°/37.2° were independently reproduced from that set.

Skeleton `null` fields are pending SNLO readings. **Do not edit non-null
fields when filling** — they are the input conditions of a recorded run
(iron rule 2: every number traces to one specific SNLO run).
