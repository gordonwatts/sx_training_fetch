# Run 3 LLP1 EMTopo calibration for #17

Use the nominal CP prescription in `atlas-corrections-experimental==1.0.0a3`.
The reference for this study was AnalysisBase 25.2.124. The samples below check
the implementation and selection, without evaluating classifier performance.

## A. Input coverage

Each row represents one production file. ServiceX delivered the complete inputs
needed by [emtopo.yaml](https://github.com/gordonwatts/atlas-corrections-experimental/blob/v1.0.0a3/examples/emtopo.yaml)
in every case. These include the constituent-scale four-vector, active area,
detector η, sampling energies, track widths and multiplicities, ghost muon segment
counts, EMTopo origin density, pileup, vertex types and event identifiers. The
checks used the original jet order, before any event or jet selection.

| Sample | Rucio file DID | Events | Jets |
|---|---|---:|---:|
| Signal 571251 | `mc23_13p6TeV:DAOD_LLP1.48941433._000005.pool.root.1` | 20,000 | 294,588 |
| QCD JZ2 | `mc23_13p6TeV:DAOD_LLP1.51282699._000001.pool.root.1` | 1,101 | 19,240 |
| ttbar | `mc23_13p6TeV:DAOD_LLP1.51282923._000001.pool.root.1` | 15,349 | 241,878 |
| data24 Main | `data24_13p6TeV:DAOD_LLP1.47617510._000001.pool.root.1` | 20,572 | 253,127 |
| data25 Main | `data25_13p6TeV:DAOD_LLP1.47954782._000001.pool.root.1` | 10,485 | 129,572 |

To repeat the input and selection checks with an authenticated ServiceX endpoint,
run the following from an editable installation, substituting a single file from
the table and choosing `mc` or `data`. Each invocation requests one transformation.

```sh
python studies/validate_calibration.py mc mc23_13p6TeV:DAOD_LLP1.48941433._000005.pool.root.1
```

## B. Independent stock comparison

On the two local Run 3 LLP1 fixtures from the
[package validation](https://github.com/gordonwatts/atlas-corrections-experimental/blob/v1.0.0a3/docs/validation.md#nominal-emtopo),
we reran stock CPRun and compiled the generated ServiceX projection locally.
The Linux PyPI wheel reproduced the ordered run and event IDs, jet counts,
pT, η, φ and mass exactly for both uproot and worker delivery. This covers
381 FullSim events (5,223 jets) and 329 data events (2,431 jets).
The five remote files above are separate production checks.

The Windows wheel with direct uproot input agreed exactly on the three training
coordinates. For 58 MC and 18 data jets with near-zero mass, the maximum absolute
mass difference was 0.0221 MeV. Mass is absent from training output. The strict
comparison below includes mass, so use Linux to reproduce the exact match.

In a clean Linux working directory per sample, set `DAOD` to the absolute local
file path and `KIND` to `mc` or `data`. Use the project environment for the first
two commands and the final comparison. Use a separate shell configured with
`asetup AnalysisBase,25.2.124` for CPRun and the worker. The generated worker
uses the singleton form of the file tracer API in that release.

```sh
python studies/validate_calibration.py "$KIND" "$DAOD" --emit worker
python -c 'from atlas_corrections_experimental import example_path; print(example_path("emtopo.yaml").read_text())' > emtopo.yaml

python "$AnalysisBase_DIR/bin/CPRun.py" --direct-driver -i "$DAOD" -t emtopo.yaml -o reference -e 500
bash worker/runner.sh -d "$DAOD" -o "$PWD/worker.root"

python studies/validate_calibration.py "$KIND" "$DAOD" --stock reference.root --worker worker.root
```

The stock command covers the full fixtures because each contains fewer than
500 events. For larger inputs use the same full entry range in all three paths.

## D. Selection migration and cleaning

The table compares the strict 40 < pT < 500 GeV, |η| < 2.5 and LooseBadLLP
requirements before trigger, truth and sample-specific cuts. Each jet is
compared to itself within the same event. Gained and lost are separate counts.

| Sample | Stored | Calibrated | Gained | Lost |
|---|---:|---:|---:|---:|
| Signal | 40,604 | 40,971 | 958 | 591 |
| QCD JZ2 | 2,397 | 2,418 | 70 | 49 |
| ttbar | 51,070 | 50,583 | 1,465 | 1,952 |
| data24 | 29,974 | 30,448 | 1,134 | 660 |
| data25 | 15,249 | 15,437 | 527 | 339 |
| **Total** | **139,294** | **139,857** | **4,154** | **3,591** |

Filtering on stored jets would irreversibly discard 4,154 accepted jets.
Keep all jets until calibration. The native
[LooseBadLLP implementation](https://gitlab.cern.ch/atlas/athena/-/blob/release/25.2.124/PhysicsAnalysis/JetMissingEtID/JetSelectorTools/Root/JetCleaningTool.cxx#L216)
skips charged-fraction cuts. For positive pT within acceptance, the only relevant
η boundary is |η| = 2. The worker keeps the native decoration if available.
Otherwise it evaluates the tool for both regions and the client selects the
decision using calibrated η. The stored-direction check agreed with native
`keep` throughout stored acceptance. No cleaning decisions changed among jets
inside the calibrated kinematic window. Recheck the two-region assumption
when changing the cleaning working point or AnalysisBase version.

For the full queries below, matching by run, event and original jet position
showed a change in track-cone membership for 68 of 40,013 common signal jets
and 106 of 49,118 common ttbar jets. One common signal jet changed LLP cone
membership. Muon-segment matching uses φ, which was unchanged. The minimum-EMF
choice was unchanged in the small BIB pilot. After the opposite-sign eμ and
EMF requirements, control-region counts changed from 209 to 201 for ttbar
and 22 to 19 for data24. These observations motivate doing matching and
sample selections after the common mask.

## E. Training query and output

The package's public `plan.extend().servicex(query)`, `request.decode` and
`plan.apply` methods worked with the existing ServiceX delivery options.
The package supplies the two event IDs. The fetcher keeps the nested cluster
lists, rejects differing jet counts, and applies the same mask to EMF and each
cluster column. No additional upstream extension point was needed.

We ran `fetch` logic with rotations on the corresponding single files and
replayed the delivered trees through Parquet writing and readback. For QCD
the full query used JZ3, `mc23_13p6TeV:DAOD_LLP1.51282238._000001.pool.root.1`.
Every output jet passed the kinematic cuts and retained clusters.

| Mode | Output rows |
|---|---:|
| Signal | 9,106 |
| QCD JZ3 | 13,932 |
| ttbar | 44,382 |
| BIB data24 | 8 |
| BIB data25 | 1 |
| Control ttbar | 201 |
| Control data24 | 19 |

In the signal delivery, correction branches excluding event IDs occupied
26.5 MB of the 159 MB compressed tree. The equivalent shares were 6.4 MB of
43 MB for QCD and 22.1 MB of 140.5 MB for ttbar. These figures exclude the
additional constituents retained by removing the early jet cut. On Windows,
replay with 1,000-event chunks took about 5 seconds each for signal and ttbar
and 1.7 seconds for QCD, including Parquet write and readback. Peak process
working set across the seven replays was 664 MiB. Larger datasets can use more
memory because the writer buffers multiple chunks per output file.
