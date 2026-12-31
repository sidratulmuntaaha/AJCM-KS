import unittest
from dataclasses import replace
from unittest.mock import patch
import random
import numpy as np
from ajcm_ks.selector import (SelectorConfig, candidate_capacity, motion_scores, ranked_pool, motion_bins,
    components, initialize, order_crossover, optimize, select_gray)
from ajcm_ks.experiments import experiment, WEIGHTS
from ajcm_ks.metrics import classification_metrics
from ajcm_ks.datasets import validate, add_validation, record, msr, MSR_TRAIN_SUBJECTS, MSR_TEST_SUBJECTS

class SelectorTests(unittest.TestCase):
    def test_capacity(self):
        self.assertEqual(candidate_capacity(100,8,2.2),8)
        self.assertEqual(candidate_capacity(100,8,17.1),19)
        self.assertEqual(candidate_capacity(4,8,15),4)
    def test_motion_strict_and_signed(self):
        frames=np.array([[[100,0],[0,0]],[[0,30],[31,0]],[[30,0],[0,255]]],dtype=np.uint8)
        np.testing.assert_array_equal(motion_scores(frames),[1,2,2])
    def test_ties(self):
        np.testing.assert_array_equal(ranked_pool([1,4,4,4,0],2),[1,2])
    def test_bins(self):
        np.testing.assert_array_equal(motion_bins([0,20,40,60,100]),[0,0,1,2,4])
        np.testing.assert_array_equal(motion_bins([1,1]),[0,0])
    def test_fitness(self):
        sims=np.array([[1,.3,.7,.2],[.3,1,.5,.8],[.7,.5,1,.1],[.2,.8,.1,1]])
        r,c,m=components([0,3],sims,np.array([0,1,2,4]),5)
        self.assertAlmostEqual(r,.8);self.assertAlmostEqual(c,.75);self.assertAlmostEqual(m,.4)
    def test_crossover_and_diversity(self):
        rng=random.Random(42)
        for _ in range(100):
            child=order_crossover((0,1,2,3),(2,3,4,5),rng)
            self.assertEqual(len(set(child)),4);self.assertEqual(child,tuple(sorted(child)))
        self.assertEqual(len(set(initialize(np.eye(12),8,rng))),8)
    def test_ga_stagnation_initial_and_fixed(self):
        c=SelectorConfig(budget=2,population=6,tournament=3)
        matrix=np.eye(6);bins=np.zeros(6,dtype=int)
        for mode,expected in [("adaptive",6),("initial",1),("fixed",40)]:
            subset,history=optimize(matrix,bins,replace(c,search=mode))
            self.assertEqual(len(history),expected);self.assertEqual(len(set(subset)),2)
            self.assertTrue(all(x<=y for x,y in zip(history,history[1:])))
    def test_bypass_and_short(self):
        g=np.zeros((5,8,8),dtype=np.uint8)
        with patch("ajcm_ks.selector.ssim",return_value=1.0):
            selected,d=select_gray(g,SelectorConfig(budget=3))
            self.assertEqual(d["candidate_count"],3);self.assertEqual(d["evaluated_populations"],0)
            self.assertEqual(len(selected),3)
            selected,d=select_gray(g,SelectorConfig(budget=8))
            self.assertTrue(d["short_video"]);self.assertEqual(len(selected),5)
    def test_structural_clipping(self):
        g=np.zeros((12,8,8),dtype=np.uint8)
        with patch("ajcm_ks.selector.ssim",return_value=-.2):
            selected,d=select_gray(g,SelectorConfig(budget=3,population=5))
            self.assertEqual(d["structural_change"],11.0);self.assertEqual(d["candidate_count"],12)
            self.assertEqual(len(set(selected)),3)
    def test_baselines(self):
        g=np.zeros((12,8,8),dtype=np.uint8)
        for name in ("uniform","random","motion"):
            c=experiment(name,budget=4)
            a,_=select_gray(g,c);b,_=select_gray(g,c)
            np.testing.assert_array_equal(a,b);self.assertEqual(len(np.unique(a)),4)
    def test_experiments(self):
        for name in list(WEIGHTS)+["pool-17","pool-34","pool-51","pool-68","fitness-R","fitness-C","fitness-M","fitness-RC","fitness-CM","fitness-RM","fitness-RCM","no-ga","fixed-ga","stop-5-1e-3"]:
            self.assertAlmostEqual(sum(experiment(name).weights),1)
        self.assertEqual(experiment("fixed-ga").fixed_populations,40)
    def test_real_ssim_if_installed(self):
        try: import skimage
        except ImportError: self.skipTest("scikit-image unavailable")
        from ajcm_ks.selector import ssim
        g=np.zeros((64,64),dtype=np.uint8)
        self.assertAlmostEqual(ssim(g,g),1)
    def test_real_video_io_if_installed(self):
        try: import cv2,skimage
        except ImportError: self.skipTest("OpenCV/scikit-image unavailable")
        from pathlib import Path
        import tempfile
        from ajcm_ks.extract import decode_video,write_frames
        from ajcm_ks.selector import analysis_frames
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"synthetic.avi"
            writer=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*"MJPG"),10,(64,64))
            if not writer.isOpened(): self.skipTest("MJPG codec unavailable")
            for i in range(12): writer.write(np.full((64,64,3),i*20,dtype=np.uint8))
            writer.release()
            frames=decode_video(p);indices,_=select_gray(analysis_frames(frames),SelectorConfig(budget=4))
            write_frames(frames,indices,Path(tmp)/"out")
            self.assertEqual(len(list((Path(tmp)/"out").glob("*.jpg"))),4)

class DataMetricsTests(unittest.TestCase):
    def test_msr_default_7_3_split(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from collections import Counter
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for a in range(1,17):
                for subject in range(1,11):
                    for ep in range(1,3):
                        (root/f"a{a:02d}_s{subject:02d}_e{ep:02d}_rgb.avi").touch()
            rows=msr(root)
            self.assertEqual(Counter(r["split"] for r in rows),{"train":1120,"test":480})
            self.assertEqual(len(MSR_TRAIN_SUBJECTS),7)
            self.assertEqual(len(MSR_TEST_SUBJECTS),3)
            self.assertFalse(set(MSR_TRAIN_SUBJECTS)&set(MSR_TEST_SUBJECTS))
            validate(add_validation(rows,"msr"))

    def test_leakage(self):
        rows=[record("c/a.avi","c","train","g1"),record("c/b.avi","c","val","g1"),record("c/c.avi","c","test","g2")]
        with self.assertRaisesRegex(ValueError,"leakage"): validate(rows)
    def test_validation_split(self):
        rows=[record(f"c/{i}.avi","c","train",f"g{i}") for i in range(5)]+[record("c/test.avi","c","test","g9")]
        new=add_validation(rows,"ucf101")
        validate(new); self.assertEqual(sum(x["split"]=="val" for x in new),1)
    def test_metrics(self):
        m=classification_metrics([[.9,.1],[.6,.4],[.2,.8]],[0,1,1])
        self.assertAlmostEqual(m["top1_pct"],100*2/3);self.assertEqual(m["errors"],1)
        self.assertEqual(m["confusion_matrix"],[[1,0],[1,1]])

if __name__=="__main__": unittest.main()
