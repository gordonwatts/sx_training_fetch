"""One-file LLP1 nominal calibration checks. See studies/calibration.md."""

import argparse
from collections import Counter
from pathlib import Path

import awkward as ak
import uproot
from atlas_corrections_experimental import Source
from func_adl_servicex_xaodr25 import FuncADLQueryPHYS

from calratio_training_data.calibration import calibration_plan
from calratio_training_data.cpp_xaod_utils import (
    add_jet_selection_tool,
    jet_clean_llp,
    llp_clean_regions,
)
from calratio_training_data.training_query import DataType, RunConfig, run_query


def projection(plan):
    """Include both native cleaning on the stored jet and the regional decisions."""
    source = add_jet_selection_tool(
        FuncADLQueryPHYS(), "m_jetCleaning_llp", "LooseBadLLP"
    )
    query = source.Select(
        lambda e: {
            "clean": [jet_clean_llp(j) for j in e.Jets("AntiKt4EMTopoJets", False)],
            "regions": [
                llp_clean_regions(j) for j in e.Jets("AntiKt4EMTopoJets", False)
            ],
        }
    )
    return plan.extend({"stored": "SmallR.pt", "eta": "SmallR.eta"}).servicex(query)


def migrations(events):
    raw = events.raw
    jets = events.nominal.SmallR
    eta = abs(jets.p4.eta)
    old_eta = abs(raw.eta)
    old_clean = raw.clean == 1
    check = (raw.regions & ak.where(old_eta < 2, 1, 2)) != 0
    if ak.any((old_eta < 2.5) & (check != old_clean)):
        raise ValueError("Regional cleaning differs from JetCleaningTool at stored eta")
    clean = (raw.regions & ak.where(eta < 2, 1, 2)) != 0
    old = (raw.stored > 40000) & (raw.stored < 500000) & (old_eta < 2.5) & old_clean
    accepted = (jets.pt_mev > 40000) & (jets.pt_mev < 500000) & (eta < 2.5)
    new = accepted & clean
    return Counter(
        events=len(raw),
        jets=int(ak.count(raw.stored)),
        stored=int(ak.sum(old)),
        calibrated=int(ak.sum(new)),
        gained=int(ak.sum(new & ~old)),
        lost=int(ak.sum(old & ~new)),
        cleaning_changes=int(ak.sum(accepted & (old_clean != clean))),
    )


def compare(events, stock):
    jets = events.nominal.SmallR
    for name, values in {
        "eventNumber": events.raw.eventNumber,
        "runNumber": events.raw.runNumber,
        "jet_pt_NOSYS": jets.pt_mev,
        "jet_eta_NOSYS": jets.p4.eta,
        "jet_phi_NOSYS": jets.p4.phi,
        "jet_m_NOSYS": jets.m_mev,
    }.items():
        if not ak.almost_equal(values, stock[name], rtol=0, atol=0, dtype_exact=False):
            raise ValueError(f"Stock mismatch in {name}")
    print("Exact stock match:", len(stock), "events,", ak.count(jets.pt_mev), "jets")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["mc", "data"])
    parser.add_argument("file", help="DAOD path or one Rucio file DID")
    parser.add_argument("--emit", type=Path, help="Generate worker only")
    parser.add_argument("--stock", type=Path, help="CPRun reference for the local DAOD")
    parser.add_argument(
        "--worker", type=Path, help="Local worker output for the same DAOD"
    )
    args = parser.parse_args()
    plan = calibration_plan(
        args.file, DataType.DATA if args.kind == "data" else DataType.QCD
    )
    request = projection(plan)
    if args.emit:
        from func_adl_xAOD.atlas.xaod.executor import atlas_xaod_executor
        from qastle import text_ast_to_python_ast

        syntax = (
            text_ast_to_python_ast(request.query.generate_selection_string())
            .body[0]
            .value
        )
        executor = atlas_xaod_executor()
        args.emit.mkdir()
        executor.write_cpp_files(executor.apply_ast_transformations(syntax), args.emit)
        # The local func_adl_xAOD 2.2.8 template predates the singleton API
        # used by AnalysisBase 25.2.124. Only adjust the tracing call.
        worker = args.emit / "query.cxx"
        worker.write_text(
            worker.read_text().replace(
                "TFileAccessTracer::enableDataSubmission",
                "TFileAccessTracer::instance().enableDataSubmission",
            )
        )
    elif args.stock:
        with uproot.open(args.stock) as root:
            stock = root["analysis"].arrays()
        source = Source(args.file)
        batches = source.iterate(plan.extend(), chunk_size=len(stock))
        (batch,) = batches
        compare(plan.apply(batch), stock)
        if args.worker:
            with uproot.open(args.worker) as root:
                events = plan.apply(request.decode(root[request.tree].arrays()))
            compare(events, stock)
            print(migrations(events))
    else:
        totals = Counter()
        for raw in run_query(args.file, request.query, RunConfig(n_files=1)):
            totals.update(migrations(plan.apply(request.decode(raw))))
        print(dict(totals))


if __name__ == "__main__":
    main()
