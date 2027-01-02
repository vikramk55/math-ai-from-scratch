"""Contracts, failure-path tests, and new bridge mathematics."""
import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.exp07_comparative_research_report import comparative_research_report as ex


class TestPrimitives(unittest.TestCase):
    def test_columns(self):
        np.testing.assert_array_equal(ex.col([{"x":"1"},{"x":"2"}],"x"),[1,2])

    def test_nonfinite_column(self):
        with self.assertRaises(ValueError):
            ex.col([{"x":"nan"}],"x")

    def test_missing_column(self):
        with self.assertRaises(KeyError):
            ex.col([{"z":"1"}],"x")

    def test_boolean_parser(self):
        self.assertTrue(ex.flag("True"))
        self.assertFalse(ex.flag("False"))

    def test_bad_boolean(self):
        with self.assertRaises(ValueError):
            ex.flag("yes")

    def test_pick(self):
        self.assertEqual(ex.pick([{"k":"1"},{"k":"2"}],k=2)["k"],"2")

    def test_duplicate_pick(self):
        with self.assertRaises(ValueError):
            ex.pick([{"k":"1"},{"k":"1"}],k=1)

    def test_group(self):
        self.assertEqual(len(ex.group_rows([{"k":"1"},{"k":"1"},{"k":"2"}],"k")),2)

    def test_audit_pass(self):
        a=ex.Audit()
        a.close("x","test",[1,2],[1,2])
        self.assertTrue(a.rows[0]["passed"])
        self.assertEqual(a.rows[0]["comparisons"],2)

    def test_audit_failure(self):
        a=ex.Audit()
        a.close("x","test",[1,2],[1,3])
        self.assertFalse(a.rows[0]["passed"])

    def test_audit_nonfinite(self):
        with self.assertRaises(ValueError):
            ex.Audit().close("x","test",[np.inf],[0])

    def test_audit_shape(self):
        with self.assertRaises(ValueError):
            ex.Audit().close("x","test",[1,2],[1])

    def test_audit_empty(self):
        with self.assertRaises(ValueError):
            ex.Audit().close("x","test",[],[])

    def test_count_mismatch(self):
        a=ex.Audit()
        a.count("x","test",2,3)
        self.assertFalse(a.rows[0]["passed"])

    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                ex.Evidence(d).read(1,"absent.csv")

    def test_empty_file(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/ex.NAMES[0]/"results"
            p.mkdir(parents=True)
            (p/"empty.csv").write_text("x\n")
            with self.assertRaises(ValueError):
                ex.Evidence(d).read(1,"empty.csv")


class TestBridges(unittest.TestCase):
    def setUp(self):
        self.audit=ex.Audit()
        self.spectral=ex.spectral_bridge(self.audit)
        self.curvature=ex.curvature_bridge(self.audit)
        self.rank=ex.rank_prediction_bridge(self.audit)

    def test_counts(self):
        self.assertEqual((len(self.spectral),len(self.curvature),len(self.rank)),(5,5,8))

    def test_all_group_checks(self):
        self.assertTrue(all(r["passed"] for r in self.audit.rows))
        self.assertEqual(len(self.audit.rows),30)

    def test_condition_number_singular_ratio(self):
        for r in self.spectral:
            self.assertAlmostEqual(r["condition_number"],(r["sigma_max"]/r["sigma_min"])**2,places=7)

    def test_whitening(self):
        r=ex.pick(self.spectral,geometry="correlated",representation="whitened")
        self.assertAlmostEqual(r["condition_number"],1)
        self.assertLess(r["final_loss_ratio"],1e-20)

    def test_standardization_not_whitening(self):
        r=ex.pick(self.spectral,geometry="correlated",representation="standardized")
        self.assertAlmostEqual(r["condition_number"],39)

    def test_minimax_rate(self):
        for r in self.spectral:
            self.assertAlmostEqual(r["eta_optimal"],2/(r["lambda_min"]+r["lambda_max"]))

    def test_quadratic_bound(self):
        self.assertTrue(all(r["final_loss_ratio"]<=r["worst_case_loss_ratio"]+1e-12 for r in self.spectral))

    def test_curvature_factor_eight(self):
        self.assertAlmostEqual(self.curvature[0]["mse_lambda_max"]/self.curvature[0]["bce_lambda_max"],8)

    def test_logistic_global_bound(self):
        self.assertTrue(all(r["bce_lambda_max"]<=r["bce_global_upper"]+1e-12 for r in self.curvature))

    def test_logistic_curvature_changes(self):
        self.assertLess(self.curvature[-1]["bce_lambda_max"],self.curvature[0]["bce_lambda_max"])

    def test_rank_zero(self):
        for r in self.rank:
            if r["rank"]==0:
                self.assertAlmostEqual(r["target_r2"],0)

    def test_full_rank(self):
        for r in self.rank:
            if r["rank"]==3:
                self.assertAlmostEqual(r["target_mse"],0)

    def test_variance_does_not_imply_prediction(self):
        r=[v for v in self.rank if v["target"]=="low_variance_target" and v["rank"]==2][0]
        self.assertGreater(r["explained_input_variance"],.9999)
        self.assertAlmostEqual(r["target_r2"],0)

    def test_same_variance_different_targets(self):
        for k in range(4):
            rows=[r for r in self.rank if r["rank"]==k]
            self.assertEqual(rows[0]["explained_input_variance"],rows[1]["explained_input_variance"])


class TestIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.out=Path(cls.tmp.name)/"report"
        cls.metadata=ex.build_report(ex.ROOT/"experiments","reference",cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_metadata(self):
        self.assertEqual(self.metadata["source_files"],27)
        self.assertEqual(self.metadata["passed_groups"],450)
        self.assertEqual(self.metadata["scalar_or_boolean_comparisons"],83614)

    def test_manifest_hashes(self):
        with (self.out/"source_manifest.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),27)
        self.assertEqual(len({(r["study"],r["file"]) for r in rows}),27)
        self.assertTrue(all(len(r["sha256"])==64 for r in rows))

    def test_dashboard_contract(self):
        data=json.loads((self.out/"dashboard_data.json").read_text())
        self.assertEqual(len(data["studies"]),6)
        self.assertEqual(len(data["rank"]),8)
        self.assertEqual(len(data["audits"]),40)

    def test_audit_corruption_detected(self):
        # Copy only Exp01's source files to a temporary tree; never mutate the repo.
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/ex.NAMES[0]/"results"
            shutil.copytree(ex.ROOT/"experiments"/ex.NAMES[0]/"results",src)
            file=src/"trajectories.csv"
            with file.open() as f:
                rows=list(csv.DictReader(f))
            rows[0]["w"]="5"
            ex.write_csv(file,rows)
            audit=ex.Audit()
            ex.audit01(ex.Evidence(d),audit)
            self.assertTrue(any(not r["passed"] for r in audit.rows))

        # The aggressive logistic run must tolerate a valid roundoff-perturbed
        # trajectory, but not a wrong initial state or an incorrect update.
        design, y = ex.log.dataset("overlap")
        eta, ridge = 20., 0.
        _, bound = ex.log.smoothness(design, ridge)
        states = ex.log.descent(design, y, eta, 200, ridge)
        alternative = states.copy()
        alternative[1, 0] += 1e-15
        for i in range(1, len(alternative)-1):
            v = alternative[i]
            alternative[i+1] = v - eta*ex.log.gradient(design, y, v, ridge)
        for label, trajectory, expected_pass in (
            ("reference", states, True),
            ("roundoff perturbation", alternative, True),
            ("incorrect initial condition", alternative.copy(), False),
            ("incorrect transition", alternative.copy(), False),
        ):
            with self.subTest(logistic_trajectory=label):
                if label == "incorrect initial condition":
                    trajectory[0, 0] += 1e-3
                if label == "incorrect transition":
                    trajectory[100, 1] += 1e-3
                audit = ex.Audit()
                ex.check_logistic_trajectory(
                    audit, "overlap_aggressive", design, y, trajectory, eta, ridge, bound)
                result = audit.rows[0]
                self.assertEqual(result["passed"], expected_pass)
                self.assertEqual(result["comparisons"], 603)
                self.assertEqual(result["atol"], ex.ATOL)
                self.assertEqual(result["rtol"], ex.RTOL)
                self.assertIn("one-step recurrence", result["check"])

    def test_fresh_layout(self):
        with tempfile.TemporaryDirectory() as d:
            for i,name in enumerate(ex.NAMES):
                target=Path(d)/name
                shutil.copytree(ex.ROOT/"experiments"/name/"results",target)
            m=ex.build_report(Path(d),"flat",Path(d)/"output")
            self.assertEqual(m["passed_groups"],450)

    def test_source_output_guard(self):
        with self.assertRaises(ValueError):
            ex.build_report(ex.ROOT/"experiments","reference",ex.ROOT/"experiments"/ex.NAMES[0]/"results")


if __name__=="__main__":
    unittest.main()
