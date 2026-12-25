# Anonymised QMCPACK for the Noether benchmark

A modified, renamed copy of [QMCPACK](https://github.com/QMCPACK/qmcpack) (commit 94a99dda), reduced to its batched GPU drivers.
Names, comments, file layout and some data conventions on the device differ from the original; do not use it for research.

| branch | content |
|---|---|
| `main` | licences and `data/`, the orbital files of the grading runs |
| `view/<module>` | the source a task of that module starts from, at the commit its task.json pins |
| `reference/<name>` | a complete program; the grader compares a submission with it. The modules were cut from four versions |

Noether's `benchmark/qmcpack-common/build_reference.sh` fetches and builds the references.
The licences in `LICENSE` and `LICENSE.third-party` apply to every branch.
