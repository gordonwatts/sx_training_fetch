import logging
from dataclasses import dataclass
from math import sqrt
from typing import Any, Dict, Generator, Optional

import awkward as ak
import uproot
import numpy as np
import servicex_local as sx_local
import vector
from func_adl import ObjectStream
from func_adl_servicex_xaodr25 import FADLStream, FuncADLQueryPHYS
from func_adl_servicex_xaodr25.calosampling import CaloSampling
from func_adl_servicex_xaodr25.xaod import xAOD
from func_adl_servicex_xaodr25.xAOD.calocluster_v1 import CaloCluster_v1
from func_adl_servicex_xaodr25.xAOD.electron_v1 import Electron_v1
from func_adl_servicex_xaodr25.xAOD.eventinfo_v1 import EventInfo_v1
from func_adl_servicex_xaodr25.xAOD.jet_v1 import Jet_v1
from func_adl_servicex_xaodr25.xAOD.muon_v1 import Muon_v1
from func_adl_servicex_xaodr25.xAOD.muonsegment_v1 import MuonSegment_v1
from func_adl_servicex_xaodr25.xAOD.trackparticle_v1 import TrackParticle_v1
from func_adl_servicex_xaodr25.xAOD.truthparticle_v1 import TruthParticle_v1
from func_adl_servicex_xaodr25.xAOD.vertex_v1 import Vertex_v1
from func_adl_servicex_xaodr25.xAOD.vxtype import VxType
from func_adl_servicex_xaodr25 import cpp_float
from servicex import deliver

from calratio_training_data.calibration import calibration_plan, is_data, select_training_jets
from calratio_training_data.processing import do_rotations
from calratio_training_data.triggers import trigger_bib_filter, trigger_cr_ttbar_filter


from calratio_training_data.constants import (
    JET_MSEG_DELTA_PHI,
    JET_TRACK_DELTA_R,
    LLP_JET_DELTA_R,
    LLP_central_eta_cut,
    LLP_Lxy_max,
    LLP_Lxy_min,
    LLP_Lz_max,
    LLP_Lz_min,
    EventLabels,
    CREventLabels,
)

from .cpp_xaod_utils import (
    add_jet_selection_tool,
    cvt_to_raw_calocluster,
    llp_clean_regions,
    track_summary_value,
    particle_radiates,
)

from calratio_training_data.fetch import DataType


vector.register_awkward()


# New data class for run configuration options
@dataclass
class RunConfig:
    ignore_cache: bool = False
    run_locally: bool = False
    output_path: str = "training.parquet"
    rotation: bool = True
    sx_backend: Optional[str] = None
    n_files: Optional[int] = None
    datatype: DataType = DataType.SIGNAL


@dataclass
class TopLevelEvent:
    """Make it easy to type-safe carry everything around.

    Note: SX will only evaluate the terms that are actually asked for in the final query!
    """

    event_info: EventInfo_v1
    vertices: FADLStream[Vertex_v1]
    pv_tracks: FADLStream[TrackParticle_v1]
    muon_segments: FADLStream[MuonSegment_v1]
    jets: FADLStream[Jet_v1]
    jet_clusters: FADLStream[FADLStream[CaloCluster_v1]]
    topo_clusters: FADLStream[CaloCluster_v1]

    # All tracks with no selection at all. From Inner Detector container
    all_tracks: FADLStream[TrackParticle_v1]

    # Truth particles
    bsm_particles: FADLStream[TruthParticle_v1]


@dataclass
class CRTopLevelEvent(TopLevelEvent):
    electrons: FADLStream[Electron_v1]
    muons: FADLStream[Muon_v1]


def request_clusters(jet: Jet_v1) -> bool:
    """Loose stored-jet cut for cluster transfer only. xAOD pT is in MeV."""
    return jet.pt() > 25000.0 and abs(jet.eta()) < 2.6


def build_preselection(data_type: DataType):
    # Start the query
    query_base = add_jet_selection_tool(
        FuncADLQueryPHYS(), "m_jetCleaning_llp", "LooseBadLLP"
    )

    # Apply any top level trigger/event selection.
    if data_type == DataType.BIB:
        query_base = trigger_bib_filter(query_base)

    is_cr = data_type in (DataType.CR_TTBAR, DataType.CR_DATA)
    if is_cr:
        query_base = trigger_cr_ttbar_filter(query_base)

    # Filter inside the constituent loop so each jet keeps its xAOD position,
    # even when it has an empty cluster list. Calibration reads every jet.
    if is_cr:
        query_base_objects = query_base.Select(
            lambda e: CRTopLevelEvent(
                event_info=e.EventInfo("EventInfo"),
                vertices=e.Vertices("PrimaryVertices").Where(
                    lambda v: v.vertexType() == VxType.VertexType.PriVtx
                ),
                pv_tracks=(
                    e.Vertices("PrimaryVertices")
                    .Where(lambda v: v.vertexType() == VxType.VertexType.PriVtx)
                    .First()
                    .trackParticleLinks()
                    .Where(lambda t: t.isValid())  # type: ignore
                ),
                muon_segments=e.MuonSegments("MuonSegments"),
                jets=e.Jets(collection="AntiKt4EMTopoJets", calibrate=False),
                jet_clusters=[
                    [
                        cvt_to_raw_calocluster(cl)
                        for cl in j.constituentLinks()
                        if request_clusters(j) and cl.isValid()
                    ]
                    for j in e.Jets(collection="AntiKt4EMTopoJets", calibrate=False)
                ],  # type: ignore
                all_tracks=e.TrackParticles("InDetTrackParticles"),
                topo_clusters=e.CaloClusters("CaloCalTopoClusters"),
                bsm_particles=e.TruthParticles("TruthBSMWithDecayParticles")
                .Where(
                    lambda truth_p: truth_p.absPdgId() == 35 or truth_p.absPdgId() == 51
                )
                .Where(lambda p: not particle_radiates(p)),
                electrons=e.Electrons("Electrons", calibrate=False),
                muons=e.Muons("Muons", calibrate=False),
            )
        )
    else:
        query_base_objects = query_base.Select(
            lambda e: TopLevelEvent(
                event_info=e.EventInfo("EventInfo"),
                vertices=e.Vertices("PrimaryVertices").Where(
                    lambda v: v.vertexType() == VxType.VertexType.PriVtx
                ),
                pv_tracks=(
                    e.Vertices("PrimaryVertices")
                    .Where(lambda v: v.vertexType() == VxType.VertexType.PriVtx)
                    .First()
                    .trackParticleLinks()
                    .Where(lambda t: t.isValid())  # type: ignore
                ),
                muon_segments=e.MuonSegments("MuonSegments"),
                jets=e.Jets(collection="AntiKt4EMTopoJets", calibrate=False),
                jet_clusters=[
                    [
                        cvt_to_raw_calocluster(cl)
                        for cl in j.constituentLinks()
                        if request_clusters(j) and cl.isValid()
                    ]
                    for j in e.Jets(collection="AntiKt4EMTopoJets", calibrate=False)
                ],  # type: ignore
                all_tracks=e.TrackParticles("InDetTrackParticles"),
                topo_clusters=e.CaloClusters("CaloCalTopoClusters"),
                bsm_particles=e.TruthParticles("TruthBSMWithDecayParticles")
                .Where(
                    lambda truth_p: truth_p.absPdgId() == 35 or truth_p.absPdgId() == 51
                )
                .Where(lambda p: not particle_radiates(p)),
            )
        )

    # Preselection
    query_preselection = query_base_objects.Where(
        lambda e: len(e.vertices) > 0  # type: ignore
        and e.vertices.First().nTrackParticles() > 0
        and len(e.jets) > 0  # type: ignore
    )

    return query_preselection


def build_training_query(datatype: DataType):
    query_preselection = build_preselection(datatype)
    simulation = not is_data(datatype)
    # func_adl resolves the optional fields at query construction time.
    is_signal = datatype == DataType.SIGNAL
    is_cr = datatype in (DataType.CR_TTBAR, DataType.CR_DATA)
    save_emf = is_cr or datatype in (DataType.BIB, DataType.TTBAR)

    # The corrections package supplies eventNumber and runNumber automatically.
    query = query_preselection.Select(
        lambda e: {
            "event_type": e.event_info.eventTypeBitmask(),
            **({"mcEventWeight": e.event_info.mcEventWeight(0)} if simulation else {}),
            #
            # Track Info
            #
            "track_pT": [t.pt() / 1000.0 for t in e.pv_tracks],
            "track_eta": [t.eta() for t in e.pv_tracks],
            "track_phi": [t.phi() for t in e.pv_tracks],
            "track_vertex_nParticles": [len(e.pv_tracks) for t in e.pv_tracks],  # type: ignore
            "track_d0": [t.d0() for t in e.pv_tracks],
            "track_z0": [t.z0() for t in e.pv_tracks],
            "track_chiSquared": [t.chiSquared() for t in e.pv_tracks],
            "track_PixelShared": [
                track_summary_value(t, xAOD.SummaryType.numberOfPixelSharedHits)
                for t in e.pv_tracks
            ],
            "track_SCTShared": [
                track_summary_value(t, xAOD.SummaryType.numberOfSCTSharedHits)
                for t in e.pv_tracks
            ],
            "track_PixelHoles": [
                track_summary_value(t, xAOD.SummaryType.numberOfPixelHoles)
                for t in e.pv_tracks
            ],
            "track_SCTHoles": [
                track_summary_value(t, xAOD.SummaryType.numberOfSCTHoles)
                for t in e.pv_tracks
            ],
            "track_PixelHits": [
                track_summary_value(t, xAOD.SummaryType.numberOfPixelHits)
                for t in e.pv_tracks
            ],
            "track_SCTHits": [
                track_summary_value(t, xAOD.SummaryType.numberOfSCTHits)
                for t in e.pv_tracks
            ],
            #
            # Muon Segments. We will convert to eta and phi after we load these guys.
            #
            "MSeg_x": [s.x() for s in e.muon_segments],
            "MSeg_y": [s.y() for s in e.muon_segments],
            "MSeg_z": [s.z() for s in e.muon_segments],
            "MSeg_px": [s.px() for s in e.muon_segments],
            "MSeg_py": [s.py() for s in e.muon_segments],
            "MSeg_pz": [s.pz() for s in e.muon_segments],
            "MSeg_t0": [s.t0() for s in e.muon_segments],
            "MSeg_chiSquared": [s.chiSquared() for s in e.muon_segments],
            #
            # Jets
            #
            "jet_clean": [llp_clean_regions(j) for j in e.jets],
            "jet_clusters_requested": [1 if request_clusters(j) else 0 for j in e.jets],
            #
            # Clusters
            #   Keep a nested list for every jet, empty if clusters were skipped.
            #   Layer definitions come from https://gitlab.cern.ch/atlas-phys-exotics-llp-mscrid
            #       /fullrun2analysis/DiVertAnalysisR21/-/blob/master/DiVertAnalysis/Root
            #       /RegionVarCalculator_calRatio.cxx?ref_type=heads#L381
            # These are a double-nested list since the jet association is implicit in the xAOD.
            "clus_eta": [
                [c.eta() for c in jet_clusters] for jet_clusters in e.jet_clusters
            ],
            "clus_phi": [
                [c.phi() for c in jet_clusters] for jet_clusters in e.jet_clusters
            ],
            "clus_pt": [
                [c.pt() / 1000.0 for c in jet_clusters]
                for jet_clusters in e.jet_clusters
            ],
            "clus_l1hcal": [
                [c.eSample(CaloSampling.CaloSample.HEC0) for c in jet_clusters]
                for jet_clusters in e.jet_clusters
            ],
            "clus_l2hcal": [
                [
                    c.eSample(CaloSampling.CaloSample.HEC1)
                    + c.eSample(CaloSampling.CaloSample.TileBar0)
                    + c.eSample(CaloSampling.CaloSample.TileGap1)
                    + c.eSample(CaloSampling.CaloSample.TileExt0)
                    for c in jet_clusters
                ]
                for jet_clusters in e.jet_clusters
            ],
            "clus_l3hcal": [
                [
                    c.eSample(CaloSampling.CaloSample.HEC2)
                    + c.eSample(CaloSampling.CaloSample.TileBar1)
                    + c.eSample(CaloSampling.CaloSample.TileGap2)
                    + c.eSample(CaloSampling.CaloSample.TileExt1)
                    for c in jet_clusters
                ]
                for jet_clusters in e.jet_clusters
            ],
            "clus_l4hcal": [
                [
                    c.eSample(CaloSampling.CaloSample.HEC3)
                    + c.eSample(CaloSampling.CaloSample.TileBar2)
                    + c.eSample(CaloSampling.CaloSample.TileGap3)
                    + c.eSample(CaloSampling.CaloSample.TileExt2)
                    for c in jet_clusters
                ]
                for jet_clusters in e.jet_clusters
            ],
            "clus_l1ecal": [
                [
                    c.eSample(CaloSampling.CaloSample.PreSamplerB)
                    + c.eSample(CaloSampling.CaloSample.PreSamplerE)
                    for c in jet_clusters
                ]
                for jet_clusters in e.jet_clusters
            ],
            "clus_l2ecal": [
                [
                    c.eSample(CaloSampling.CaloSample.EMB1)
                    + c.eSample(CaloSampling.CaloSample.EME1)
                    + c.eSample(CaloSampling.CaloSample.FCAL0)
                    for c in jet_clusters
                ]
                for jet_clusters in e.jet_clusters
            ],
            "clus_l3ecal": [
                [
                    c.eSample(CaloSampling.CaloSample.EMB2)
                    + c.eSample(CaloSampling.CaloSample.EME2)
                    + c.eSample(CaloSampling.CaloSample.FCAL1)
                    for c in jet_clusters
                ]
                for jet_clusters in e.jet_clusters
            ],
            "clus_l4ecal": [
                [
                    c.eSample(CaloSampling.CaloSample.EMB3)
                    + c.eSample(CaloSampling.CaloSample.EME3)
                    + c.eSample(CaloSampling.CaloSample.FCAL2)
                    for c in jet_clusters
                ]
                for jet_clusters in e.jet_clusters
            ],
            "clus_time": [
                [c.time() for c in jet_clusters] for jet_clusters in e.jet_clusters
            ],
            **(
                {
                    "LLP_eta": [p.eta() for p in e.bsm_particles],
                    "LLP_phi": [p.phi() for p in e.bsm_particles],
                    "LLP_pt": [p.pt() / 1000.0 for p in e.bsm_particles],
                    "LLP_pdgid": [p.absPdgId() for p in e.bsm_particles],
                    "LLP_Lz": [
                        p.decayVtx().z() if p.hasDecayVtx() else 0.0
                        for p in e.bsm_particles
                    ],
                    "LLP_Lxy": [
                        (
                            sqrt(p.decayVtx().x() ** 2 + p.decayVtx().y() ** 2)
                            if p.hasDecayVtx()
                            else 0.0
                        )
                        for p in e.bsm_particles
                    ],
                }
                if is_signal
                else {}
            ),
            **(
                {
                    "jet_emf": [j.getAttribute[cpp_float]("EMFrac") for j in e.jets],
                }
                if save_emf
                else {}
            ),
            **(
                {
                    "electron_charge": [el.charge() for el in e.electrons],
                    "muon_charge": [mu.charge() for mu in e.muons],
                }
                if is_cr
                else {}
            ),
        }
    )

    return query


def fetch_raw_training_data(ds_name: str, config: RunConfig = RunConfig()):
    """Calibrate before any jet-dependent selection, matching or rotation."""
    plan = calibration_plan(ds_name, config.datatype)
    request = plan.extend().servicex(build_training_query(config.datatype))
    for arrays in run_query(ds_name, request.query, config):
        batch = request.decode(arrays)
        observed_data = (batch.raw.event_type & 1) == 0
        if ak.any(observed_data != plan.sample.data):
            raise ValueError("EventInfo data/MC flag disagrees with requested dataset type")
        selected = select_training_jets(plan.apply(batch))
        if len(selected):
            yield selected


def convert_to_training_data(
    data: Dict[str, ak.Array],
    datatype: DataType,
    ds_name: str,
    rotation: bool = True,
) -> ak.Array:
    """
    Convert raw data dictionary to training data format.

    Args:
        raw_data (Dict[str, ak.Array]): The raw data as returned by run_query.
        datatype (DataType): Type of data we are using, given by required command
                        line input.

    Returns:
        ak.Record: The processed training data, suitable for writing to parquet.
    """
    # Build the constructs we can use to do matching (associated them with 3D vectors!).
    jets = ak.values_astype(
        ak.zip(
            {
                "pt": data["jet_pt"],
                "eta": data["jet_eta"],
                "phi": data["jet_phi"],
            },
            with_name="Momentum3D",
        ),
        np.float32,
    )

    tracks = ak.values_astype(
        ak.zip(
            {
                "eta": data.track_eta,  # type: ignore
                "phi": data.track_phi,  # type: ignore
                "pt": data.track_pT,  # type: ignore
                "vertex_nParticles": data.track_vertex_nParticles,  # type: ignore
                "d0": data.track_d0,  # type: ignore
                "z0": data.track_z0,  # type: ignore
                "chiSquared": data.track_chiSquared,  # type: ignore
                "PixelShared": data.track_PixelShared,  # type: ignore
                "SCTShared": data.track_SCTShared,  # type: ignore
                "PixelHoles": data.track_PixelHoles,  # type: ignore
                "SCTHoles": data.track_SCTHoles,  # type: ignore
                "PixelHits": data.track_PixelHits,  # type: ignore
                "SCTHits": data.track_SCTHits,  # type: ignore
            },
            with_name="Momentum3D",
        ),
        np.float32,
    )

    msegs = ak.values_astype(
        ak.zip(
            {
                "x": data.MSeg_x,  # type: ignore
                "y": data.MSeg_y,  # type: ignore
                "z": data.MSeg_z,  # type: ignore
                "t0": data.MSeg_t0,  # type: ignore
                "chiSquared": data.MSeg_chiSquared,  # type: ignore
            },
            with_name="Vector3D",
        ),
        np.float32,
    )

    msegs_p = ak.values_astype(
        ak.zip(
            {
                "px": data.MSeg_px,  # type: ignore
                "py": data.MSeg_py,  # type: ignore
                "pz": data.MSeg_pz,  # type: ignore
            },
            with_name="Momentum3D",
        ),
        np.float32,
    )

    clusters = ak.values_astype(
        ak.zip(
            {
                "eta": data.clus_eta,  # type: ignore
                "phi": data.clus_phi,  # type: ignore
                "pt": data.clus_pt,  # type: ignore
                "l1hcal": data.clus_l1hcal,  # type: ignore
                "l2hcal": data.clus_l2hcal,  # type: ignore
                "l3hcal": data.clus_l3hcal,  # type: ignore
                "l4hcal": data.clus_l4hcal,  # type: ignore
                "l1ecal": data.clus_l1ecal,  # type: ignore
                "l2ecal": data.clus_l2ecal,  # type: ignore
                "l3ecal": data.clus_l3ecal,  # type: ignore
                "l4ecal": data.clus_l4ecal,  # type: ignore
                "time": data.clus_time,  # type: ignore
            },
            with_name="Momentum3D",
        ),
        np.float32,
    )

    event_mask = slice(None)

    # If we are doing BIB, select only the jet with minimum EMF per event.
    if datatype == DataType.BIB:
        jet_emf = ak.values_astype(data["jet_emf"], np.float32)
        min_emf_idx = ak.argmin(jet_emf, axis=1)
        # Create boolean mask: True for jets at the minimum EMF index per event
        local_idx = ak.local_index(jets.pt, axis=1)
        bib_mask = local_idx == min_emf_idx

        jets = jets[bib_mask]
        clusters = clusters[bib_mask]

    # If we are doing signal, then we only want LLP's that are close to jets.
    if datatype == DataType.SIGNAL:
        llps = ak.values_astype(
            ak.zip(
                {
                    "eta": data["LLP_eta"],
                    "phi": data["LLP_phi"],
                    "pt": data["LLP_pt"],
                    "Lz": data["LLP_Lz"],
                    "Lxy": data["LLP_Lxy"],
                },
                with_name="Momentum3D",
            ),
            np.float32,
        )

        if ak.count(llps) == 0:
            logging.info(
                f"No LLPs were found in a chunk of {len(data['jet_pt'])} events."
            )
            return ak.Array([])

        # Next make sure the LLP's decay in the calorimeter region.
        # if they are in the central region, then Lxy must be between LLP_Lxy_min and LLP_Lxy_max
        # if they are in the end-cap region, then Lz must be between LLP_Lz_min and LLP_Lz_max
        llps = llps[  # type: ignore
            (abs(llps.eta) < LLP_central_eta_cut)
            & (llps.Lxy > LLP_Lxy_min)
            & (llps.Lxy < LLP_Lxy_max)
            | (abs(llps.eta) >= LLP_central_eta_cut)
            & (abs(llps.Lz) > LLP_Lz_min)
            & (abs(llps.Lz) < LLP_Lz_max)
        ]

        if ak.count(llps) == 0:
            logging.info(
                "No LLPs decaying in the calorimeter region were found in a chunk "
                f"of {len(data['jet_pt'])} events."
            )
            return ak.Array([])

        llp_jet_pairs = ak.cartesian(
            {
                "jet": jets,
                "llp": llps,
            },
            axis=1,
            nested=True,
        )

        delta_r_jet_llp = llp_jet_pairs.jet.deltaR(llp_jet_pairs.llp)
        jets_near_llps_mask = ak.any(delta_r_jet_llp < LLP_JET_DELTA_R, axis=-1)

        # Window the jets (and clusters, which come pre-associated with the jets) to
        # only those near LLPs.
        if ak.count(jets_near_llps_mask) == 0:
            logging.info(
                f"No LLPs near jets were found in a chunk of {len(data['jet_pt'])} events."
            )
            return ak.Array([])

        jets = jets[jets_near_llps_mask]
        clusters = clusters[jets_near_llps_mask]

        # And for those jets, get a match LLP. Easiest is to re-run the matching.
        llp_jet_pairs = ak.cartesian(
            {
                "jet": jets,
                "llp": llps,
            },
            axis=1,
            nested=True,
        )
        llp_match_jet_index = ak.argmin(
            llp_jet_pairs.jet.deltaR(llp_jet_pairs.llp), axis=-1
        )
        llp_match_jet = llps[llp_match_jet_index]

    # CR-specific event-level selection applied before per-jet expansion.
    # Event selection for control region with ttbar dataset
    if datatype in (DataType.CR_TTBAR, DataType.CR_DATA):
        electron_charge = ak.values_astype(data["electron_charge"], np.int8)
        muon_charge = ak.values_astype(data["muon_charge"], np.int8)
        jet_emf = ak.values_astype(data["jet_emf"], np.float32)

        has_pos_e = ak.any(electron_charge > 0, axis=1)
        has_neg_e = ak.any(electron_charge < 0, axis=1)
        has_pos_mu = ak.any(muon_charge > 0, axis=1)
        has_neg_mu = ak.any(muon_charge < 0, axis=1)

        # opposite-sign  e-mu
        os_emu_mask = (has_pos_e & has_neg_mu) | (has_neg_e & has_pos_mu)
        if not ak.any(os_emu_mask):
            return ak.Array([])

        event_mask = os_emu_mask
        jets = jets[event_mask]
        tracks = tracks[event_mask]
        clusters = clusters[event_mask]
        msegs = msegs[event_mask]
        msegs_p = msegs_p[event_mask]

        # EMF selection is per jet, so apply it only after the event-level e-mu
        # selection has been applied to all event-shaped arrays.
        emf_mask = jet_emf[event_mask] > 0.97
        jets = jets[emf_mask]
        clusters = clusters[emf_mask]

    # Signal-region TTBAR (hadronic) selection: keep only jets with EMF < 0.97.
    # This is the per-jet complement of the CR's > 0.97 cut, applied on the default
    # (signal-region) path with no event-level pre-mask.
    if datatype == DataType.TTBAR:
        jet_emf = ak.values_astype(data["jet_emf"], np.float32)
        emf_mask = jet_emf[event_mask] < 0.97
        jets = jets[emf_mask]
        clusters = clusters[emf_mask]

    # If there are no jets, then we don't need to do any of this.
    if not ak.any(ak.num(jets) > 0):
        return ak.Array([])  # type: ignore

    # Compute DeltaR between each jet and all tracks in the same event
    jet_track_pairs = ak.cartesian({"jet": jets, "track": tracks}, axis=1, nested=True)
    delta_r = jet_track_pairs.jet.deltaR(jet_track_pairs.track)
    track_mask = delta_r < JET_TRACK_DELTA_R
    nearby_tracks = jet_track_pairs.track[track_mask]

    # delta-phi matching for muon segments.
    jet_mseg_pairs = ak.cartesian(
        {
            "jet": jets,
            "mseg": ak.zip({"x": msegs, "p": msegs_p}),
        },
        axis=1,
        nested=True,
    )
    delta_phi = jet_mseg_pairs.jet.deltaphi(jet_mseg_pairs.mseg.x)
    mseg_mask = abs(delta_phi) < JET_MSEG_DELTA_PHI
    nearby_msegs = jet_mseg_pairs.mseg[mseg_mask]

    # Fill this dict with the leaves we want in the training data.
    per_jet_training_data_dict = {}

    # Build the final per-jet training data. This requires reshaping and broadcasting
    # a number of arrays we have.
    per_jet_training_data_dict["runNumber"] = ak.flatten(
        ak.broadcast_arrays(data["runNumber"][event_mask], jets.pt)[0], axis=1
    )
    per_jet_training_data_dict["eventNumber"] = ak.flatten(
        ak.broadcast_arrays(data["eventNumber"][event_mask], jets.pt)[0], axis=1
    )
    if datatype in (DataType.SIGNAL, DataType.QCD, DataType.TTBAR, DataType.CR_TTBAR):
        per_jet_training_data_dict["mcEventWeight"] = ak.flatten(
            ak.broadcast_arrays(data["mcEventWeight"][event_mask], jets.pt)[0], axis=1
        )
    if datatype in (DataType.BIB, DataType.CR_DATA):
        # Giving BIB data mcEventWeight of 1
        # Follows convention from CalRatioTrainer
        per_jet_training_data_dict["mcEventWeight"] = ak.Array(
            [1.0] * len(per_jet_training_data_dict["runNumber"])
        )

    # # The top level jet information.
    per_jet_training_data_dict["pt"] = ak.flatten(jets.pt, axis=1)
    per_jet_training_data_dict["eta"] = ak.flatten(jets.eta, axis=1)
    per_jet_training_data_dict["phi"] = ak.flatten(jets.phi, axis=1)

    # Tracks, clusters, and muon segments.
    per_jet_training_data_dict["tracks"] = ak.flatten(nearby_tracks, axis=1)
    per_jet_training_data_dict["clusters"] = ak.flatten(clusters, axis=1)
    per_jet_training_data_dict["msegs"] = ak.flatten(
        ak.zip(
            {
                "etaPos": nearby_msegs.x.eta,
                "phiPos": nearby_msegs.x.phi,
                "etaDir": nearby_msegs.p.eta,
                "phiDir": nearby_msegs.p.phi,
                "t0": nearby_msegs.x.t0,
                "chiSquared": nearby_msegs.x.chiSquared,
            }
        ),
        axis=1,
    )

    # And LLP's if we are doing signal
    if datatype == DataType.SIGNAL and len(jets) > 0:
        per_jet_training_data_dict["llp"] = ak.flatten(llp_match_jet, axis=1)

    # Using mask to remove jets with no clusters
    counts = ak.num(per_jet_training_data_dict["clusters"].pt)
    empty_mask = counts > 0

    # Warning for empty jets
    if len(empty_mask) - sum(empty_mask) > 0:
        logging.warning(
            "Found jets with no clusters! Those jets have been filtered out."
        )

    # Rewriting dict with mask applied to all arrs
    per_jet_training_data_dict = {
        key: arr[empty_mask] for key, arr in per_jet_training_data_dict.items()
    }

    # Doing rotations on tracks, clusters, msegs
    if rotation:
        # Needed for rotations
        flat_filtered_jets = ak.flatten(jets, axis=1)[empty_mask]

        per_jet_training_data_dict["tracks"] = do_rotations(
            per_jet_training_data_dict["tracks"], "track", flat_filtered_jets
        )
        per_jet_training_data_dict["clusters"] = do_rotations(
            per_jet_training_data_dict["clusters"], "cluster"
        )
        per_jet_training_data_dict["msegs"] = do_rotations(
            per_jet_training_data_dict["msegs"], "mseg", flat_filtered_jets
        )

    if datatype in (DataType.BIB, DataType.QCD, DataType.TTBAR):
        n = len(per_jet_training_data_dict["pt"])

        # Define a single dummy record
        dummy_llp = ak.zip(
            {
                "eta": np.float32(0.0),
                "phi": np.float32(0.0),
                "pt": np.float32(0.0),
                "Lz": np.float32(0.0),
                "Lxy": np.float32(0.0),
            },
            with_name="Momentum3D",
        )

        # Repeat it n times using ak.Array + ak.broadcast_arrays
        llp = ak.Array([dummy_llp] * n)
        llp = ak.with_name(llp, "Momentum3D")  # ensure record name is preserved

        # Mask everything if you want a nullable array
        mask = ak.Array([False] * n)
        llp = ak.mask(llp, mask)

        per_jet_training_data_dict["llp"] = llp

    # Adding labels
    label_map = {
        DataType.SIGNAL: EventLabels.signal.value,
        DataType.BIB: EventLabels.BIB.value,
        DataType.QCD: EventLabels.QCD.value,
        DataType.TTBAR: EventLabels.ttbar.value,
        DataType.CR_TTBAR: CREventLabels.MC.value,
        DataType.CR_DATA: CREventLabels.data.value,
    }
    label_value = label_map[datatype]

    per_jet_training_data_dict["label"] = ak.Array(
        [label_value] * len(per_jet_training_data_dict["pt"])
    )

    # Finally, build the data we will write out!
    training_data = ak.zip(
        per_jet_training_data_dict, with_name="Momentum3D", depth_limit=1
    )

    return training_data  # type: ignore


def fetch_training_data_to_file(ds_name: str, config: RunConfig):
    result_list = fetch_training_data(ds_name, config)

    # Finally, write it out into a training file.
    # Accumulate the file data into a single file by concatenation.
    data_queue = []
    file_index = 0
    event_size = 0
    event_count = 0
    for r in result_list:
        if len(r) == 0:
            continue
        data_queue.append(r)
        event_size += r.nbytes
        event_count += len(r)
        if (event_size / 1_073_741_824) >= 4:  # 4 GB in-memory
            ak.to_parquet(
                ak.concatenate(data_queue, axis=0),
                config.output_path.replace(".parquet", f"_{file_index:03d}.parquet"),
                compression="ZSTD",
                compression_level=-7,
            )
            logging.info(
                f"Writing file {file_index:03d} with in-memory size "
                f"{event_size/1_073_741_824:0.2f} GB and "
                f"{sum(len(e) for e in data_queue):,} jets."
            )
            data_queue = []
            file_index += 1
            event_size = 0

    if len(data_queue) > 0:
        full_file_data = ak.concatenate(data_queue, axis=0)
        if ak.count(full_file_data) > 0:
            ak.to_parquet(
                full_file_data,
                config.output_path.replace(".parquet", f"_{file_index:03d}.parquet"),
                compression="ZSTD",
                compression_level=-7,
            )

    if event_count > 0:
        logging.info(f"Wrote out a total of {event_count:,} jets to " f"files.")
    else:
        logging.warning("No jets were written out! Turn on logging to see why (-v)")


def fetch_training_data(ds_name, config: RunConfig):
    raw_data = fetch_raw_training_data(ds_name, config)
    for ar in raw_data:
        yield convert_to_training_data(
            ar,
            datatype=config.datatype,
            ds_name=ds_name,
            rotation=config.rotation,
        )


def run_query(
    ds_name: str,
    query: ObjectStream,
    config: RunConfig = RunConfig(ignore_cache=False, run_locally=False),
) -> Generator[Dict[str, ak.Array], Any, None]:
    # Build the ServiceX spec and run it.
    from .sx_utils import build_sx_spec

    spec, backend_name, adaptor = build_sx_spec(
        query,
        ds_name,
        prefer_local=config.run_locally,
        backend_name=config.sx_backend,
        n_files=config.n_files,
    )
    if config.run_locally or backend_name == "local-backend":
        sx_result = sx_local.deliver(
            spec, adaptor=adaptor, ignore_local_cache=config.ignore_cache
        )
    else:
        if config.run_locally:
            raise ValueError(f"Unable to run dataset {ds_name} locally.")
        sx_result = deliver(
            spec, servicex_name=backend_name, ignore_local_cache=config.ignore_cache
        )

    # Bound the number of unfiltered jets and nested constituents in memory.
    if sx_result is None:
        raise ValueError("No result from ServiceX!")

    entries = 0
    sample_name = spec.Sample[0].Name  # type: ignore
    if not sx_result[sample_name]:
        raise RuntimeError(f"ServiceX returned no files for {sample_name}")
    for file in sx_result[sample_name]:
        with uproot.open(file) as root:
            for chunk in root["atlas_xaod_tree"].iterate(step_size=1000, library="ak"):
                entries += len(chunk)
                yield chunk

    logging.info(f"Received {entries} entries.")
