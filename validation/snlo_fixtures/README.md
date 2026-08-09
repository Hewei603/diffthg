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
| `pwmixlp_lbo_shg1064.json` | PW-mix-LP | SHG efficiency curve — **all 9 points done 2026-08-08**, agreement <0.036% over eta = 1.1e-4 … 0.944; degeneracy factor *and* depletion term locked; dz convergence PASS |
| `pwmixlp_lbo_shg1064_1p0E6_300z.dat` | PW-mix-LP | Raw z-resolved output at 1.0e6 W/beam, 300 z steps (6 significant digits) |
| `pwmixlp_lbo_shg1064_1p0E6_600z.dat` | PW-mix-LP | Same point at 600 z steps — the convergence-check pair |
| `pwmixlp_lbo_thg_cascade.json` | PW-mix-LP | Cascade THG stage 2 (SFG 1064+532→354.7), chained from the stage-1 `.DAT` — **run 2026-08-08, PASS**, all compared quantities within 0.06%, Manley-Rowe spread 2.4e-6 |
| `pwmixlp_lbo_thg_cascade_stage2_300z.dat` | PW-mix-LP | Raw z-resolved stage-2 output, 301 rows (6 significant digits) |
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

## Driving the SNLO GUI from a script

SNLO has no CLI or batch mode, but its APL+Win forms are reachable through UI
Automation, and the 2026-08-08 scan was collected that way. Three things make
it reliable — see `_automation_note` in `pwmixlp_lbo_shg1064.json`:

1. **Set edit boxes with `EM_SETSEL` + `WM_CHAR` posted straight to the control
   `hwnd`.** `SendKeys` is routed through the active IME: sending `1.0E3` to a
   power field with Microsoft Pinyin active produced `1.0の`.
2. **`Apx_Button` exposes no UIA Invoke pattern**, so buttons need a real mouse
   click. Verify with `WindowFromPoint` that the cursor is actually over the
   target `hwnd` before clicking, and abort otherwise — SNLO's windows are
   easily covered by other applications, and a blind click lands elsewhere.
3. **Each `Edit` reports its current text in the UIA `Name` property**
   (`ValuePattern` is *not* supported). So every write can be read back and
   every fixed input re-verified before each run.

The bottom multi-line `Edit` of a form holds the hint text before a run and the
results afterwards — poll it to detect completion.
