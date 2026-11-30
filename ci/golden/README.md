# ci/golden — the golden bit records of the Core 0.14 migration

Every public estimator the migration replaced was recorded at the pre-migration commit (`record.jl`, run once), leaf by leaf,
as bits; `replay.jl` solves every case with its replacement and compares `===`, under each case's explicit field mapping and
the listed deliberate changes (`intended_changes.toml`). The design is the spec's §8 (`docs/design/core-0.14-spec.md`).

| File | What it does |
|---|---|
| `bits.jl` | the record format and walker, the comparator (`FieldMap`), the record sets and the CPU selection |
| `cases.jl` | a case, a replay case, the group module, `replay_cases(g)`, a group's record entries (`case_entries`) and the replayed comparison |
| `fixtures/`, `record/`, `replay/` | per group: the fixtures both sides solve, the old solves (the record side) and the new ones |
| `record.jl` | records the reference set, at the pre-migration commit (its header says how) |
| `replay.jl` | the gate: every group of the running CPU's record set, `===` |
| `record_platform.jl` | records a replayed set for this CPU from a confirmed commit |
| `digest.jl` | prints a replacement's whole-record digest (a whole-case intended change) |
| `framework_tests.jl` | the framework's own tests |

## One record set per CPU model

A float kernel's bits depend on the CPU: the same code is fused and vectorized differently on another instruction set, so a
record is `===` only on the CPU model it was made on. The comparison stays exact; the records are keyed by the CPU
(`Sys.cpu_info()`'s model string) instead. There is no tolerance mode.

- `records/` is the **reference** set: recorded by `record.jl` at the pre-migration commit on the owner's desktop
  (`records/PLATFORM.toml`: `kind = "reference"` and its CPU). It is the truth every change is judged against.
- `platforms/<cpu slug>/` holds a **replayed** set: the outputs of `replay.jl`'s cases (each case's fixture and outcome) at a
  commit whose replay against the reference set was `===` on the reference CPU, run on one node of another CPU model. Its
  `PLATFORM.toml` states `kind = "replayed"`, the `cpu`, the `commit`, the `node`, the Julia version and the date.

Every side serialises a value one way: `bit_record` (an exception, `outcome_record`'s `exception_record`) in the latest world
— a function or a `showerror` method a group defined after the process started is the one printed — and a group's entries
are `case_entries` for `record.jl`, `record_platform.jl` and the replayed comparison alike. A lock in a result is opaque
(its type): its words are a mutex's state and owner.

`replay.jl` reads the set of the running CPU and refuses a CPU without one, naming the CPU and every set. On a replayed set it
compares each case's fixture and outcome `===` under no mapping: the field mappings and the intended changes were applied
when the set was recorded (they are the reference's, from the old records to the new code).

## Recording a replayed set

Only from a commit the reference replay has confirmed: run `replay.jl` on the desktop at that commit, exit 0 in both modes
(package images, and `--pkgimages=no` with a writable depot prepended). Then, on the node, with the checkout at that commit and
unmodified:

```bash
bash ci/slurm/submit_golden.sh --record <node> <confirmed commit>   # pinned to <node>; or run record_platform.jl there directly
```

`record_platform.jl` refuses a checkout that is not the confirmed commit, a modified tree, and a CPU that has a set already (a
new set replaces the old from a newly confirmed commit, after the old is removed). Commit the new `platforms/<slug>/`.

## Replaying

On the desktop, the reference set, as the spec's §8 states:

```bash
JULIA_LOAD_PATH="@:$PWD:@stdlib" julia -t 1 --startup-file=no --project=VisualGeometryToolkitEstimation/test ci/golden/replay.jl [group …]
```

On the cluster, against a replayed set, pinned to its node (a run on another CPU model is refused by the harness):

```bash
bash ci/slurm/submit_golden.sh <cpu slug>
```

A deliberate change of a recorded value after a replayed set exists is first listed against the reference
(`intended_changes.toml`, confirmed on the desktop), and the replayed set is then recorded again from that confirmed commit.
