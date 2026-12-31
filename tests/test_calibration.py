from types import SimpleNamespace

import awkward as ak
import pytest

from calratio_training_data.calibration import calibration_plan, select_training_jets
from calratio_training_data.fetch import DataType


def test_selection_uses_corrected_momentum_and_preserves_original_indices():
    # Deliberately different event sizes, empty event, noncontiguous surviving
    # jets, clusters of different lengths and both sides of the cleaning cut.
    raw = ak.Array(
        [
            dict(
                eventNumber=123,
                jet_clean=[1, 3, 2, 3, 1, 2, 3],
                jet_emf=list(range(7)),
                clus_pt=[[1, 2], [3], [4], [5], [6], [7], [8]],
                track_pT=[11],
            ),
            dict(
                eventNumber=456, jet_clean=[3], jet_emf=[0], clus_pt=[[9]], track_pT=[]
            ),
            dict(eventNumber=789, jet_clean=[], jet_emf=[], clus_pt=[], track_pT=[]),
        ]
    )
    jets = ak.zip(
        {
            "pt_mev": [[49000, 40000, 45000, 500000, 90000, 90000, 90000], [20000], []],
            "p4": ak.zip(
                {
                    "eta": [[1, 0, -2, 1, 2.1, 1.9, 2.5], [1], []],
                    "phi": [[0, 1, 2, 3, 0, 1, 2], [1], []],
                }
            ),
        }
    )
    events = SimpleNamespace(raw=raw, nominal=SimpleNamespace(SmallR=jets))
    out = select_training_jets(events)
    assert ak.to_list(out.eventNumber) == [123]
    assert ak.to_list(out.jet_pt) == [[49, 45]]
    assert ak.to_list(out.jet_eta) == [[1, -2]]
    assert ak.to_list(out.jet_phi) == [[0, 2]]
    assert ak.to_list(out.jet_emf) == [[0, 2]]
    assert ak.to_list(out.clus_pt) == [[[1, 2], [4]]]
    assert ak.to_list(out.track_pT) == [[11]]
    raw["clus_pt"] = ak.Array([[[1]], [[2]], []])
    with pytest.raises(ValueError, match="clus_pt"):
        select_training_jets(events)


@pytest.mark.parametrize("datatype", list(DataType))
def test_run3_llp1_plan(datatype, mocker):
    # Do not require a network connection or installed GroupData in CI.
    plan = mocker.patch("atlas_corrections_experimental.Corrections.plan")
    calibration_plan("sample", datatype)
    data = datatype in {DataType.DATA, DataType.BIB, DataType.CR_DATA}
    plan.assert_called_once_with(tier="LLP1", run=3, data=data)


def test_fastsim_rejected():
    with pytest.raises(ValueError, match="FastSim"):
        calibration_plan(
            "mc23_13p6TeV.123.sample.deriv.DAOD_LLP1.e123_a123_r1", DataType.QCD
        )
