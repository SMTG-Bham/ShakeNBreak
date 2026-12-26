"""Tests for the ``shakenbreak.mlip`` module."""

import os
import shutil
import tempfile
import unittest
import warnings
from unittest.mock import patch

import numpy as np
import pytest
from ase.calculators.lj import LennardJones
from ase.io import read

from shakenbreak import mlip


def lj_calculator():
    """Modified LJ calculator for CdTe (otherwise forces very small at CdTe bond lengths)."""
    return LennardJones(sigma=2.87 / 2 ** (1 / 6), epsilon=0.1, rc=6.0, smooth=True)


class MlipTestCase(unittest.TestCase):
    def setUp(self):
        self.DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "ase")
        self.original_dir = os.getcwd()

        # Make a temporary copy of the data folder
        self.tmp_dir = tempfile.mkdtemp()
        self.cdte_dir = os.path.join(self.tmp_dir, "CdTe")
        shutil.copytree(
            os.path.join(self.DATA_DIR, "CdTe"),
            self.cdte_dir,
            ignore=shutil.ignore_patterns("ase_relax*"),
        )
        self.distorted_folder = os.path.join(self.cdte_dir, "v_Cd_0", "Bond_Distortion_10.0%")

    def tearDown(self):
        os.chdir(self.original_dir)
        shutil.rmtree(self.tmp_dir)

    def test_load_mlip_unsupported(self):
        with pytest.raises(ValueError, match="Unsupported MLIP"):
            mlip._load_mlip_calculator(
                mlip="a",
                model=None,
            )

    def test_load_mace(self):
        pytest.importorskip("mace")
        # test model loading
        mlip._load_mlip_calculator(mlip="MACE", model="small")

        # test loading heads
        mlip._load_mlip_calculator(mlip="MACE", model="mh-0", head="omol")

        # test incorrect model heads
        with pytest.raises(ValueError, match="not in model heads"):
            mlip._load_mlip_calculator(mlip="MACE", model="mh-0", head="a")

    def test_invalid_optimiser(self):
        with pytest.raises(ValueError, match="not found in ASE"):
            mlip.relax_distortion_folder(self.distorted_folder, lj_calculator(), optimiser="test")

    def test_relax_single_distortion(self):
        for optimiser in ["BFGS", "LBFGS", "FIRE"]:
            with self.subTest(optimiser=optimiser):
                folder = os.path.join(self.tmp_dir, optimiser)
                shutil.copytree(self.distorted_folder, folder)

                energy, converged = mlip.relax_distortion_folder(
                    folder, lj_calculator(), optimiser=optimiser, steps=500, fmax=0.05, calc_label="lj"
                )

                assert converged
                relaxed = read(os.path.join(folder, "ase_relaxed.xyz"))
                assert relaxed.info["converged"] is True
                assert relaxed.info["calc_label"] == "lj"
                assert np.isclose(relaxed.get_potential_energy(), energy)

    def test_relax_single_defect_folder(self):
        defect_dir = os.path.join(self.cdte_dir, "v_Cd_0")
        distortions = [
            "Bond_Distortion_-10.0%",
            "Bond_Distortion_0.0%",
            "Bond_Distortion_10.0%",
            "Dimer",
            "Unperturbed",
        ]

        results = mlip.relax_all(lj_calculator(), path=defect_dir, steps=500, fmax=0.05, calc_label="lj")

        # Output dict should be {v_Cd_0: {Unperturbed: ..., ...}
        assert list(results) == ["v_Cd_0"]
        assert sorted(results["v_Cd_0"]) == distortions

        # Check each distortion folder
        for distortion, (energy, converged) in results["v_Cd_0"].items():
            with self.subTest(distortion=distortion):
                folder = os.path.join(defect_dir, distortion)
                assert converged
                relaxed = read(os.path.join(folder, "ase_relaxed.xyz"))
                assert relaxed.info["converged"] is True
                assert relaxed.info["calc_label"] == "lj"
                assert np.isclose(relaxed.get_potential_energy(), energy)
                assert os.path.isfile(os.path.join(folder, "ase_relax_trj.xyz"))
                assert os.path.isfile(os.path.join(folder, "ase_relax.log"))

    def test_relax_multiple_defect_folders(self):
        defect_dir = os.path.join(self.cdte_dir)
        distortions = [
            "Bond_Distortion_-10.0%",
            "Bond_Distortion_0.0%",
            "Bond_Distortion_10.0%",
            "Dimer",
            "Unperturbed",
        ]

        # Only checks which folders are found, so 1 step is enough
        results = mlip.relax_all(lj_calculator(), path=defect_dir, steps=1, calc_label="lj")
        # Output dict should be {v_Cd_0: {Unperturbed: ..., ...}
        assert list(results) == ["v_Cd_+1", "v_Cd_0"]
        # Check both folders ran
        assert sorted(results["v_Cd_0"]) == distortions
        assert sorted(results["v_Cd_+1"]) == distortions

    def test_relax_all_from_folder(self):
        # Workflow after snb-regenerate: relax all folders, add a "_from_" folder (as written by
        # write_retest_inputs), then rerun relax_all, which should only relax the new folder
        defect_dir = os.path.join(self.cdte_dir, "v_Cd_+1")
        mlip.relax_all(lj_calculator(), path=defect_dir, steps=500, fmax=0.05, calc_label="lj")

        # Dummy distorted structure file from v_Cd_0 to be relaxed in the +1 state
        from_folder = os.path.join(defect_dir, "Bond_Distortion_-10.0%_from_0")
        os.mkdir(from_folder)
        source_folder = os.path.join(self.cdte_dir, "v_Cd_0", "Bond_Distortion_-10.0%")
        atoms = read(os.path.join(source_folder, "input_structure.xyz"))
        atoms.info = {"charge": 1}
        atoms.write(os.path.join(from_folder, "input_structure.xyz"), format="extxyz")

        results = mlip.relax_all(lj_calculator(), path=defect_dir, steps=500, fmax=0.05, calc_label="lj")

        # New folder is in the results and relaxed, keeping its charge
        assert "Bond_Distortion_-10.0%_from_0" in results["v_Cd_+1"]
        energy, converged = results["v_Cd_+1"]["Bond_Distortion_-10.0%_from_0"]
        assert converged
        relaxed = read(os.path.join(from_folder, "ase_relaxed.xyz"))
        assert np.isclose(relaxed.get_potential_energy(), energy)
        assert relaxed.info["charge"] == 1
        assert relaxed.info["calc_label"] == "lj"

    def test_unconverged(self):
        _, converged = mlip.relax_distortion_folder(self.distorted_folder, lj_calculator(), steps=2)
        assert not converged
        relaxed = read(os.path.join(self.distorted_folder, "ase_relaxed.xyz"))
        assert relaxed.info["converged"] is False

    def test_restart(self):
        _, converged = mlip.relax_distortion_folder(self.distorted_folder, lj_calculator(), steps=2)
        assert not converged
        relaxed = read(os.path.join(self.distorted_folder, "ase_relaxed.xyz"))
        assert relaxed.info["converged"] is False

        orig_nsteps = len(read(os.path.join(self.distorted_folder, "ase_relax_trj.xyz"), index=":"))

        # Capture the printed output of the second run only, to check that it restarts
        with patch("builtins.print") as mock_print:
            _, converged = mlip.relax_distortion_folder(
                self.distorted_folder, lj_calculator(), steps=500, fmax=0.05
            )
        printed = [str(call) for call in mock_print.call_args_list]
        assert any("restarting from last frame of ase_relax_trj.xyz" in text for text in printed)

        new_relaxed = read(os.path.join(self.distorted_folder, "ase_relaxed.xyz"))
        assert new_relaxed.info["converged"] is True
        frames = read(os.path.join(self.distorted_folder, "ase_relax_trj.xyz"), index=":")

        # Initial frame on restart shouldn't be written to ase_relax_trj.xyz again, so the
        # first new frame differs from the last frame of first run.
        assert not np.allclose(frames[orig_nsteps - 1].positions, frames[orig_nsteps].positions)

    def test_skip_convergence(self):
        energy, converged = mlip.relax_distortion_folder(
            self.distorted_folder, lj_calculator(), steps=500, fmax=0.05, calc_label="lj"
        )

        assert converged

        # calc=None would raise an error if the calculator were used, so this also checks
        # that nothing is relaxed
        with patch("builtins.print") as mock_print:
            skipped_energy, skipped_converged = mlip.relax_distortion_folder(
                self.distorted_folder, calc=None, fmax=0.05
            )

        assert skipped_converged
        assert np.isclose(skipped_energy, energy)
        printed = [str(call) for call in mock_print.call_args_list]
        assert any("already converged, skipping" in text for text in printed)

    def test_rerun_tighter_fmax(self):
        # Converge with a loose fmax first
        mlip.relax_distortion_folder(self.distorted_folder, lj_calculator(), fmax=0.1, steps=500)
        relaxed = read(os.path.join(self.distorted_folder, "ase_relaxed.xyz"))
        loose_fmax = np.linalg.norm(relaxed.get_forces(), axis=1).max()
        assert loose_fmax > 0.01  # otherwise the rerun below would be skipped

        # A tighter fmax should warn and rerun, rather than skip
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _, converged = mlip.relax_distortion_folder(
                self.distorted_folder, lj_calculator(), fmax=0.01, steps=500
            )
        assert converged
        assert any("greater than the current criterion 0.01" in str(warning.message) for warning in w)
        relaxed = read(os.path.join(self.distorted_folder, "ase_relaxed.xyz"))
        assert np.linalg.norm(relaxed.get_forces(), axis=1).max() < 0.01

        # Going back to the looser fmax should skip (calc=None would error if used)
        _, converged = mlip.relax_distortion_folder(self.distorted_folder, calc=None, fmax=0.1)
        assert converged

    def test_label_mismatch(self):
        mlip.relax_distortion_folder(self.distorted_folder, lj_calculator(), steps=500, calc_label="lj1")

        with pytest.raises(ValueError, match="relaxed with 'lj1', not 'lj2'"):
            mlip.relax_distortion_folder(
                self.distorted_folder, lj_calculator(), steps=500, calc_label="lj2"
            )

    def test_label_mismatch_trajectory(self):
        # Unconverged run, then remove ase_relaxed.xyz (as if the job was killed before
        # writing it), so the label check happens on the trajectory instead
        mlip.relax_distortion_folder(self.distorted_folder, lj_calculator(), steps=2, calc_label="lj1")
        os.remove(os.path.join(self.distorted_folder, "ase_relaxed.xyz"))

        with pytest.raises(ValueError, match=r"ase_relax_trj.xyz was relaxed with 'lj1', not 'lj2'"):
            mlip.relax_distortion_folder(self.distorted_folder, lj_calculator(), steps=2, calc_label="lj2")

    def test_label_none(self):
        # No error when either the previous run or the rerun has no label, as they can't be checked
        for first_label, second_label in [("lj", None), (None, "lj")]:
            with self.subTest(first_label=first_label, second_label=second_label):
                folder = os.path.join(self.tmp_dir, f"{first_label}_{second_label}")
                shutil.copytree(self.distorted_folder, folder)

                mlip.relax_distortion_folder(folder, lj_calculator(), steps=2, calc_label=first_label)
                _, converged = mlip.relax_distortion_folder(
                    folder, lj_calculator(), steps=500, fmax=0.05, calc_label=second_label
                )
                assert converged

    def test_label_in_every_frame(self):
        # Every trajectory frame has the label, so restarts from the trajectory can be checked
        mlip.relax_distortion_folder(self.distorted_folder, lj_calculator(), steps=5, calc_label="lj")
        frames = read(os.path.join(self.distorted_folder, "ase_relax_trj.xyz"), index=":")
        assert len(frames) == 6  # initial structure + 5 steps
        for frame in frames:
            assert frame.info["calc_label"] == "lj"

    def test_relax_all_from_defect_folder(self):
        # Run from within the defect folder (path="."), as with snb-run-ase
        os.chdir(os.path.join(self.cdte_dir, "v_Cd_0"))  # tearDown changes back
        results = mlip.relax_all(lj_calculator(), steps=1)

        assert list(results) == ["v_Cd_0"]
        assert sorted(results["v_Cd_0"]) == [
            "Bond_Distortion_-10.0%",
            "Bond_Distortion_0.0%",
            "Bond_Distortion_10.0%",
            "Dimer",
            "Unperturbed",
        ]

    def test_relax_all_from_distortion_folder(self):
        # Run from within a single distortion folder (path="."): the defect and distortion
        # names should still be taken from the folder names, rather than "."
        os.chdir(self.distorted_folder)  # tearDown changes back
        with patch("builtins.print") as mock_print:
            results = mlip.relax_all(lj_calculator(), steps=1)

        assert list(results) == ["v_Cd_0"]
        assert list(results["v_Cd_0"]) == ["Bond_Distortion_10.0%"]
        # Printed messages use the folder name rather than "."
        mock_print.assert_any_call("Relaxing Bond_Distortion_10.0%...")

    def test_relax_all_path_distortion_folder(self):
        # Set `path` to a single distortion folder, from another working directory: only that
        # folder should be relaxed
        results = mlip.relax_all(lj_calculator(), path=self.distorted_folder, steps=1)

        assert list(results) == ["v_Cd_0"]
        assert list(results["v_Cd_0"]) == ["Bond_Distortion_10.0%"]
        assert os.path.isfile(os.path.join(self.distorted_folder, "ase_relaxed.xyz"))
        # Other distortion folders of the defect are not relaxed
        unperturbed_folder = os.path.join(self.cdte_dir, "v_Cd_0", "Unperturbed")
        assert not os.path.isfile(os.path.join(unperturbed_folder, "ase_relaxed.xyz"))

    def test_relax_all_restores_working_directory(self):
        # relax_all changes into `path`, so check the working directory is changed back, both
        # after relaxing and after returning early when no distortion folders are found
        start_dir = os.getcwd()

        mlip.relax_all(lj_calculator(), path=self.cdte_dir, steps=1)
        assert os.getcwd() == start_dir

        empty_dir = os.path.join(self.tmp_dir, "empty")
        os.mkdir(empty_dir)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "No distortion folders" warning
            mlip.relax_all(lj_calculator(), path=empty_dir)
        assert os.getcwd() == start_dir

    def test_relax_all_no_folders(self):
        empty_dir = os.path.join(self.tmp_dir, "empty")
        os.mkdir(empty_dir)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            results = mlip.relax_all(lj_calculator(), path=empty_dir)

        assert results == {}
        assert any(
            "No distortion folders containing `input_structure.xyz` were found" in str(warning.message)
            for warning in w
        )

    def test_relax_all_input_file(self):
        # Rename the input files in v_Cd_0, to use a non-default input_file
        defect_dir = os.path.join(self.cdte_dir, "v_Cd_0")
        for distortion in os.listdir(defect_dir):
            os.rename(
                os.path.join(defect_dir, distortion, "input_structure.xyz"),
                os.path.join(defect_dir, distortion, "start.xyz"),
            )

        # With the default input_file, nothing is found
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            results = mlip.relax_all(lj_calculator(), path=defect_dir, steps=1)
        assert results == {}
        assert any("`input_structure.xyz`" in str(warning.message) for warning in w)

        # With input_file="start.xyz", all distortion folders are found and relaxed
        results = mlip.relax_all(lj_calculator(), path=defect_dir, steps=1, input_file="start.xyz")
        assert len(results["v_Cd_0"]) == 5
        for distortion in results["v_Cd_0"]:
            assert os.path.isfile(os.path.join(defect_dir, distortion, "ase_relaxed.xyz"))
