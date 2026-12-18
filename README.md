# CoupledXYAer · simulated row assignment for QOBLIB-03

**Archit Chadalawada and Dhinakaran Vinayagamurthy · IBM Quantum**

Independent simulator study for the [minimum Birkhoff decomposition benchmark](https://github.com/ZIB-AOPT/QOBLIB/tree/55384509a610f040bea517a6c16079ce5c4edf0d/03-birkhoff). This repository is separate from FloorCutLayers. It is **not** an IBM hardware experiment, a QOBLIB acceptance notice, or a claim of quantum advantage.

The simulator uses the classical portfolio up to its initial incumbent, then tests candidate weight dictionaries by solving a constrained row assignment with a coupled depth-two XY-QAOA circuit. The task is to agree on shared column counts, not to reproduce known assignments. The classical decoder checks exact feasibility and constructs a decomposition from valid assignments. [Protocol, representation, and timing](METHOD.md) · [Frozen eligibility](results/large_xy/design.json) · [Recorded results](results/benchmark/scores.csv) · [Ordered samples and trials](results/benchmark/runs.jsonl).

## Observations

Nine previously inspected dense cases at orders 13–15 had 17 qualifying cores at ≤16 compact qubits. All 90 ideal Aer trials improved the initial incumbent and reached their respective best observed K. The simulation used 170 circuit executions and 21,760 simulated shots, with **zero QPU seconds**. The purpose of this selected cohort is reproducibility, not a generalization claim. Matched controls were run from scratch on the same matrices, not credited as quantum trials.

| Method | Strict gains / 90 trials | Terms saved across trials | Median elapsed |
|---|---:|---:|---:|
| Uniform | 56 | 56 | 284 ms |
| Annealing | 90 | 100 | 286 ms |
| Coupled XY, ideal Aer | 90 | 100 | 295 ms |

Annealing matched the simulator on final K. A stronger classical solver, FloorCutLayers, uses one fewer term per matrix. The new method should be compared as a controlled simulator experiment and not as a leaderboard record. The measured machine was an Apple M5 Max, 36 GiB, 18 logical CPUs, macOS 27.2.1, Python 3.15.2, NumPy 2.5.5, SciPy 1.18.1, Qiskit 2.6.3 and Qiskit Aer 0.18.4. The Runtime package is a dependency of local fake-backend helpers, not a live service requirement.

## Reproduce

Use a separate environment and a reviewed checkout of [QOBLIB at 5538450](https://github.com/ZIB-AOPT/QOBLIB/tree/55384509a610f040bea517a6c16079ce5c4edf0d) as `UP`. Alternatively `python3 -I fetch.py NEW_DIRECTORY` obtains the pinned files through the GitHub CLI. No IBM credentials are required. The simulator benchmark is `standalone_xy.py`; other modules contain helpers from exploratory studies, not additional steps required for this run.

```sh
python3 -m pip install -r requirements.txt
: "${UP:?Set UP to the pinned QOBLIB checkout}"
D=$(mktemp -d)
python3 -I standalone_xy.py "$UP" "$D/run"
python3 -I export.py "$UP" "$D/run" "$D/package"
python3 -I -m unittest discover -s . -p 'test_*.py'
```

To audit and re-export the original trial records rather than repeat the simulations, run `python3 -I export.py "$UP" results/benchmark "$D/frozen" --submission-date 2026-12-18`. The export cross-checks the actual sample indices, initial and final witnesses against frozen core data, never used as optimization answers. It requires the exact recorded cohort. Do not change the stored domain files to hide differences between software versions. The exporter uses [submission.json](submission.json); omit `--submission-date` for today's date and supply `--reference` if the implementation link changes.

The export prints a root under `03-birkhoff/submissions/`. To validate set `PKG` to that root:

```sh
: "${PKG:?Set PKG to the extracted submission root}"
cargo build --release --locked --manifest-path "$UP/03-birkhoff/check/Cargo.toml"
python3 -I -S validate.py "$UP" "$PKG"
```

For actual submission a human must confirm metadata, review the solver and controls, check the current QOBLIB policies, and run the current upstream checker. QOBLIB inputs: ZIB-AOPT/QOBLIB contributors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Koch et al.](https://doi.org/10.1038/s43588-026-00991-1) · [QAOA sampling for graph decompositions](https://arxiv.org/abs/2509.10657) · [structure-aware peeling](https://arxiv.org/abs/2612.22172). See [LICENSE](LICENSE) for the source notice.

## AI disclosure

`generated` — Claude Code with Gemini 4 Neon and GPT 6.3 Astra generated solver, circuit and verification code, test and export code, and submission prose. No language model participates in the optimization or numerical checks.
