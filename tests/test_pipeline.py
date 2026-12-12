"""Executable computational invariants; real-data checks are enforced in the CLI."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from eeg_pipeline.io import Marker, extract_markers, independently_check_pulses, reconstruct_phases, first_complete_cycle
from eeg_pipeline.core import tile, band_integral, spectral_features, connectivity, independent_wpli, network_summary
from eeg_pipeline.stats import bh, exact_permutation, exact_signflip, paired_dz, hedges_g

C=json.loads((Path(__file__).resolve().parents[1]/"config/pipeline.json").read_text())

class MarkerTests(unittest.TestCase):
    def fixture(self):
        # includes repeated T1_V1 at different signed indices and a multi-sample pulse
        x=np.zeros((3,100))
        for sample,i,t,v,length in [(1,1,2,1,2),(15,-1,2,1,1),(20,2,2,3,1),(30,-2,2,3,1),
                            (40,3,1,1,1),(45,4,1,1,1),(55,5,1,2,1),(65,6,1,3,1),(75,7,1,4,1),(90,8,1,1,1)]:
            x[:,sample:sample+length]=np.array([i,t,v])[:,None]
        return x

    def test_pulses_sign_and_first_cycle(self):
        x=self.fixture();m=extract_markers(x);a=independently_check_pulses(x,m)
        self.assertEqual(len(m),10);self.assertEqual(a["raw_nonzero_samples"],11);self.assertEqual(a["multi_sample_runs"],1)
        self.assertEqual(m[0].end_sample_exclusive,3)
        b,t=reconstruct_phases(m,100,"Active")
        self.assertEqual([(z.start,z.stop) for z in b],[(1,15),(20,30)])
        self.assertEqual(t[-1].end_source,"recording_end_censored")
        cycle=first_complete_cycle(t,C["within_active"]["phase_codes"])
        self.assertEqual(cycle[0].start,45)
        self.assertEqual(cycle[-1].stop,90)

    def test_bad_boundary_and_duplicate(self):
        x=self.fixture();x[:,15]=[-9,2,1]
        with self.assertRaises(ValueError): reconstruct_phases(extract_markers(x),100,"Active")
        x=self.fixture();x[:,15]=[2,2,3]
        with self.assertRaises(ValueError): reconstruct_phases(extract_markers(x),100,"Active")
        x=self.fixture();x[:,45]=[3,1,1]
        with self.assertRaises(ValueError): reconstruct_phases(extract_markers(x),100,"Active")
        x=self.fixture();x[:,15]=0
        with self.assertRaises(ValueError): reconstruct_phases(extract_markers(x),100,"Active")

    def test_epoch_bounds(self):
        x=np.arange(100)[None,:]
        ep,starts=tile(x,7,60,10,32)
        self.assertEqual(starts.tolist(),[7,17,27]);self.assertEqual(ep[2,0,-1],36)
        self.assertEqual(len(tile(x,5,9,10)[0]),0)

class NumericalTests(unittest.TestCase):
    def test_band_integrals(self):
        f=np.arange(0,51,.5);p=np.ones(len(f))
        a=[band_integral(f,p,*b) for b in C["bands"].values()]
        self.assertAlmostEqual(sum(a),band_integral(f,p,4,30))
        self.assertAlmostEqual(band_integral(f,p,4.1,7.7),3.6)

    def test_spectral_partition(self):
        r=np.random.default_rng(5);x=r.normal(size=(9,14,512))
        rois={r:[C["channels"].index(ch) for ch in v] for r,v in C["rois"].items()}
        f=spectral_features(x,256,C["bands"],rois)
        np.testing.assert_allclose(f["relative"].sum(axis=1),1,atol=1e-10)

    def test_connectivity_reference(self):
        x=np.random.default_rng(8).normal(size=(9,14,512))
        m,e=connectivity(x,256,C["bands"],2,C["connectivity"])
        ref=independent_wpli(x,256,C["bands"],2)
        np.testing.assert_allclose(e,ref,atol=1e-10,rtol=0)
        self.assertEqual(e.shape,(91,3))
        self.assertTrue((e<0).any())
        np.testing.assert_allclose(m,m.transpose(0,2,1))
        rois={r:[C["channels"].index(ch) for ch in v] for r,v in C["rois"].items()}
        n=network_summary(m[0],C["channels"],rois)
        self.assertEqual(len(n),13)
        self.assertAlmostEqual(n[("global","Global")],e[:,0].mean())

    def test_statistics(self):
        self.assertEqual(exact_permutation([3,4],[1,2]),(2/6,6))
        self.assertEqual(exact_signflip([1,2,3]),(2/8,8))
        self.assertAlmostEqual(paired_dz([1,2,3]),2)
        np.testing.assert_allclose(bh([.01,.03,.04,.80]),[.04,.05333333333333334,.05333333333333334,.8])
        self.assertGreater(hedges_g(np.array([3,4]),np.array([1,2])),0)

if __name__=="__main__": unittest.main()
