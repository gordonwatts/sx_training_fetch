"""Nominal Run 3 LLP1 EMTopo calibration on the full, ordered jet collection."""

import re
from pathlib import Path
from urllib.request import url2pathname

import awkward as ak
from atlas_corrections_experimental import Corrections, Events, Plan, example_path

from .constants import min_jet_pt, max_jet_pt
from .fetch import DataType


def is_data(datatype: DataType) -> bool:
    return datatype in (DataType.BIB, DataType.CR_DATA, DataType.DATA)


def calibration_plan(dataset: str, datatype: DataType) -> Plan:
    job = Corrections.from_yaml(example_path("emtopo.yaml"))
    data = is_data(datatype)
    # Local DAODs allow the package to check stream, simulation and branch metadata.
    if dataset.startswith("file://"):
        return job.plan(url2pathname(dataset[7:]), tier="LLP1", run=3, data=data)
    if "://" not in dataset and Path(dataset).is_file():
        return job.plan(dataset, tier="LLP1", run=3, data=data)
    # The delivered tree lacks the original DAOD FileMetaData. Reject known
    # fast simulation production tags before submitting the request.
    tags = dataset.rpartition("DAOD_LLP1.")[-1]
    if not data and re.search(r"(?:^|[._])a\d+(?:[._]|$)", tags):
        raise ValueError("LLP1 EMTopo calibration requires FullSim MC, not FastSim")
    return job.plan(tier="LLP1", run=3, data=data)


def select_training_jets(events: Events) -> ak.Array:
    """Apply one mask to calibrated jets and their original nested constituents."""
    raw = events.raw
    jets = events.nominal.SmallR
    pt = jets.pt_mev / 1000.0
    eta = jets.p4.eta
    # ServiceX projects both sets of columns in original xAOD order.
    counts = ak.num(jets)
    for name in raw.fields:
        if name.startswith(("clus_", "jet_")) and not ak.all(
            ak.num(raw[name]) == counts
        ):
            raise ValueError(f"{name}: jet count differs from calibration inputs")

    region = ak.where(abs(eta) < 2, 1, 2)
    keep = (
        (pt > min_jet_pt)
        & (pt < max_jet_pt)
        & (abs(eta) < 2.5)
        & ((raw.jet_clean & region) != 0)
    )
    # An empty cluster list alone cannot distinguish a skipped jet from one
    # with no valid links. Catch migrations before training drops empty lists.
    missed = keep & (raw.jet_clusters_requested == 0)
    if ak.any(missed):
        event = raw.eventNumber[ak.any(missed, axis=1)][0]
        raise ValueError(
            f"ServiceX skipped clusters for a calibrated jet in event {event}. "
            "Loosen the cluster preselection and rerun the fetch."
        )
    columns = {
        name: raw[name][keep] if name.startswith(("clus_", "jet_")) else raw[name]
        for name in raw.fields
        if name not in ("jet_clean", "jet_clusters_requested", "event_type")
    }
    columns.update(jet_pt=pt[keep], jet_eta=eta[keep], jet_phi=jets.p4.phi[keep])
    return ak.zip(columns, depth_limit=1)[ak.any(keep, axis=1)]
