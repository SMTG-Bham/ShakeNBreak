"""Tests for the ``shakenbreak.energy_lowering_distortions`` module."""

import os
import shutil
import tempfile
import unittest
import warnings
from unittest.mock import Mock, patch

import ase
import numpy as np
from doped.utils.efficiency import Structure
from monty.serialization import dumpfn, loadfn
from test_cli import if_present_rm, setup_ase_defect_dirs

from shakenbreak import energy_lowering_distortions
from shakenbreak.analysis import _cached_calculate_atomic_disp
from shakenbreak.distortions import rattle
from shakenbreak.io import read_structure_w_ase


# https://stackoverflow.com/questions/54838354/
# python-how-can-i-assert-a-mock-object-was-not-called-with-specific-arguments
def assert_not_called_with(self, *args, **kwargs):
    """Assert that the mock object was not called with the given arguments."""
    try:
        self.assert_called_with(*args, **kwargs)
    except AssertionError:
        return
    raise AssertionError(
        f"Expected {self._format_mock_call_signature(args, kwargs)} to not have been called."
    )


Mock.assert_not_called_with = assert_not_called_with


class EnergyLoweringDistortionsTestCase(unittest.TestCase):
    def setUp(self):
        self.DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
        self.EXAMPLE_RESULTS = os.path.join(self.DATA_DIR, "example_results")
        self.VASP_CDTE_DATA_DIR = os.path.join(self.DATA_DIR, "vasp/CdTe")
        self.CASTEP_DATA_DIR = os.path.join(self.DATA_DIR, "castep")
        self.CP2K_DATA_DIR = os.path.join(self.DATA_DIR, "cp2k")
        self.FHI_AIMS_DATA_DIR = os.path.join(self.DATA_DIR, "fhi_aims")
        self.ESPRESSO_DATA_DIR = os.path.join(self.DATA_DIR, "quantum_espresso")
        self.ASE_DATA_DIR = os.path.join(self.DATA_DIR, "ase")
        self.V_Cd_minus_0pt55_structure = Structure.from_file(
            f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_-55.0%/CONTCAR"
        )

        # create fake distortion folders for testing functionality:
        for defect_dir in ["Int_Cd_2_+1", "vac_1_Cd_-1", "vac_1_Cd_-2"]:
            if not os.path.exists(f"{self.VASP_CDTE_DATA_DIR}/{defect_dir}"):
                os.mkdir(f"{self.VASP_CDTE_DATA_DIR}/{defect_dir}")
        # Int_Cd_2_+1 without data, to test warnings
        V_Cd_1_dict = {"distortions": {-0.075: -205.740}, "Unperturbed": -205.800}
        dumpfn(
            V_Cd_1_dict,
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/vac_1_Cd_-1.yaml"),
        )
        V_Cd_2_dict = {"distortions": {-0.35: -206.000}, "Unperturbed": -205.800}
        dumpfn(
            V_Cd_2_dict,
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-2/vac_1_Cd_-2.yaml"),
        )

        self.defect_charges_dict = {
            "vac_1_Cd": [0, -1, -2],
            "Int_Cd_2": [1],
        }  # explicitly set

        self.defect_folders_list = [
            "Int_Cd_2_0",
            "Int_Cd_2_+1",
            "Int_Cd_2_-1",
            "Int_Cd_2_+2",
            "as_1_Cd_on_Te_+1",
            "as_1_Cd_on_Te_+2",
            "sub_1_In_on_Cd_+1",
        ]

        self.orig_castep_0pt3_files = os.listdir(
            f"{self.CASTEP_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_30.0%"
        )
        self.orig_cp2k_0pt3_files = os.listdir(f"{self.CP2K_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_30.0%")
        self.orig_fhi_aims_0pt3_files = os.listdir(
            f"{self.FHI_AIMS_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_30.0%"
        )
        self.orig_espresso_0pt3_files = os.listdir(
            f"{self.ESPRESSO_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_30.0%"
        )
        self.orig_ase_0pt3_files = os.listdir(
            f"{self.ASE_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_30.0%"
        )

    def tearDown(self):
        # removed generated folders
        for data_dir in [
            self.VASP_CDTE_DATA_DIR,
            self.CASTEP_DATA_DIR,
            self.CP2K_DATA_DIR,
            self.FHI_AIMS_DATA_DIR,
            self.ESPRESSO_DATA_DIR,
        ]:
            for defect_dir in [*self.defect_folders_list, "vac_1_Cd_-1", "vac_1_Cd_-2", "vac_1_Cd_-3"]:
                if_present_rm(os.path.join(data_dir, defect_dir))

        # remove generated files
        for data_dir, orig_files in [
            (self.CASTEP_DATA_DIR, self.orig_castep_0pt3_files),
            (self.CP2K_DATA_DIR, self.orig_cp2k_0pt3_files),
            (self.FHI_AIMS_DATA_DIR, self.orig_fhi_aims_0pt3_files),
            (self.ESPRESSO_DATA_DIR, self.orig_espresso_0pt3_files),
            (self.ASE_DATA_DIR, self.orig_ase_0pt3_files),
        ]:  # everything but VASP data dir
            if_present_rm(os.path.join(data_dir, "vac_1_Cd_0", "fake_vac_1_Cd_0.yaml"))
            if_present_rm(os.path.join(data_dir, "vac_1_Cd_0", "vac_1_Cd_0.yaml"))
            if_present_rm(os.path.join(data_dir, "vac_1_Cd_0", "default_INCAR"))
            for defect_dir in os.listdir(os.path.join(data_dir, "vac_1_Cd_0")):
                if "Bond_Distortion_30.0%" not in defect_dir and os.path.isdir(
                    os.path.join(data_dir, "vac_1_Cd_0", defect_dir)
                ):
                    if_present_rm(os.path.join(data_dir, "vac_1_Cd_0", defect_dir))

            for file in os.listdir(os.path.join(data_dir, "vac_1_Cd_0", "Bond_Distortion_30.0%")):
                if file not in orig_files:
                    if_present_rm(os.path.join(data_dir, "vac_1_Cd_0", "Bond_Distortion_30.0%", file))

        if os.path.exists(f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_-10.0%/CONTCAR_original"):
            shutil.move(
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_-10.0%/CONTCAR_original",
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_-10.0%/CONTCAR",
            )
        if os.path.exists(f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/vac_1_Cd_0_original.yaml"):
            shutil.move(
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/vac_1_Cd_0_original.yaml",
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/vac_1_Cd_0.yaml",
            )

    def test__format_distortion_directory_name(self):
        assert (
            energy_lowering_distortions._format_distortion_directory_name(
                "Unperturbed", 2, "my_defect_species", "my_output_path"
            )
            == "my_output_path/my_defect_species/Unperturbed_from_+2"
        )
        assert (
            energy_lowering_distortions._format_distortion_directory_name(
                "Rattled", -2, "my_defect_species", "my_output_path"
            )
            == "my_output_path/my_defect_species/Rattled_from_-2"
        )
        assert (
            energy_lowering_distortions._format_distortion_directory_name(
                "Unperturbed_from_+3", 2, "my_defect_species", "my_output_path"
            )
            == "my_output_path/my_defect_species/Unperturbed_from_+3"
        )
        assert (
            energy_lowering_distortions._format_distortion_directory_name(
                "Rattled_from_-3", -2, "my_defect_species", "my_output_path"
            )
            == "my_output_path/my_defect_species/Rattled_from_-3"
        )
        assert (
            energy_lowering_distortions._format_distortion_directory_name(
                -0.35, 7, "my_defect_species", "my_output_path"
            )
            == "my_output_path/my_defect_species/Bond_Distortion_-35.0%_from_+7"
        )
        assert (
            energy_lowering_distortions._format_distortion_directory_name(
                "35.0%_from_+1", 1, "my_defect_species", "my_output_path"
            )
            == "my_output_path/my_defect_species/Bond_Distortion_35.0%_from_+1"
        )
        assert (
            energy_lowering_distortions._format_distortion_directory_name(
                "35.0%", 2, "my_defect_species", "my_output_path"
            )
            == "my_output_path/my_defect_species/Bond_Distortion_35.0%_from_+2"
        )

    def test_read_defects_directories(self):
        """Test reading defect directories and parsing to dictionaries."""
        for defect_dir in ["Int_Cd_2_+1", "vac_1_Cd_-1", "vac_1_Cd_-2"]:
            if_present_rm(os.path.join(self.VASP_CDTE_DATA_DIR, defect_dir))
        defect_charges_dict_cdte = energy_lowering_distortions.read_defects_directories(
            self.VASP_CDTE_DATA_DIR
        )
        defect_charges_dict_tio2 = energy_lowering_distortions.read_defects_directories(
            os.path.join(self.DATA_DIR, "vasp")
        )
        defect_charges_dict = {**defect_charges_dict_cdte, **defect_charges_dict_tio2}
        assert defect_charges_dict == {
            "v_O_s1": [0],
            "v_Ca_s0": [0],
            "vac_1_Ti": [0],
            "vac_1_Cd": [0],
            "v_Ge_s16": [0],
            "Va_O1": [1],
        }

        for i in self.defect_folders_list:
            os.mkdir(os.path.join(self.VASP_CDTE_DATA_DIR, i))

        defect_charges_dict_cdte = energy_lowering_distortions.read_defects_directories(
            self.VASP_CDTE_DATA_DIR
        )
        defect_charges_dict = {**defect_charges_dict_cdte, **defect_charges_dict_tio2}
        expected_dict = {
            "Int_Cd_2": [2, -1, 1, 0],
            "as_1_Cd_on_Te": [1, 2],
            "sub_1_In_on_Cd": [1],
            "vac_1_Cd": [0],
            "vac_1_Ti": [0],
            "v_O_s1": [0],
            "v_Ca_s0": [0],
            "v_Ge_s16": [0],
            "Va_O1": [1],
        }
        assert defect_charges_dict.keys() == expected_dict.keys()
        for i, charges in expected_dict.items():  # Need to do this way to allow different list orders
            assert sorted(defect_charges_dict[i]) == sorted(charges)

    def test_get_energy_lowering_distortions(self):
        """
        Test get_energy_lowering_distortions() function, as well
        as write_retest_inputs and the internal functions called
        by get_energy_lowering_distortions().
        """
        with patch("builtins.print") as mock_print, warnings.catch_warnings(record=True) as w:
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            low_energy_defects_dict = energy_lowering_distortions.get_energy_lowering_distortions(
                self.defect_charges_dict, self.VASP_CDTE_DATA_DIR
            )
        print([str(warning.message) for warning in w])  # for debugging
        mock_print.assert_any_call("\nvac_1_Cd")
        mock_print.assert_any_call(
            "vac_1_Cd_0: Energy difference between minimum, found with -0.55 bond distortion, "
            "and unperturbed: -0.76 eV."
        )
        mock_print.assert_any_call(
            "Energy lowering distortion found for vac_1_Cd with charge 0. Adding to "
            "low_energy_defects dictionary."
        )
        mock_print.assert_any_call(
            "No energy lowering distortion with energy difference greater than min_e_diff = "
            "0.05 eV found for vac_1_Cd with charge -1."
        )
        mock_print.assert_any_call(
            "vac_1_Cd_-2: Energy difference between minimum, found with -0.35 bond distortion, "
            "and unperturbed: -0.20 eV."
        )
        mock_print.assert_any_call(
            "Problem parsing final, low-energy structure for -0.35 bond distortion of "
            f"vac_1_Cd_-2 at {self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-2/Bond_Distortion_-35.0"
            "%. This species will be skipped and will not be included in "
            "low_energy_defects (check relaxation calculation and folder)."
        )
        mock_print.assert_any_call("\nInt_Cd_2")
        mock_print.assert_any_call(
            "No data parsed for Int_Cd_2_+1. This species will be skipped and will not be "
            "included in the low_energy_defects charge state lists (and so energy lowering "
            "distortions found for other charge states will not be applied for this species)."
        )
        mock_print.assert_not_called_with(
            "No energy lowering distortion with energy difference greater than min_e_diff = "
            "0.05 eV found for Int_Cd_2 with charge +1."
        )
        mock_print.assert_any_call("\nComparing and pruning defect structures across charge states...")
        mock_print.assert_any_call(
            "Problem parsing structures for vac_1_Cd_-1. This species will be skipped and will "
            "not be included in low_energy_defects (check relaxation folders with output "
            "structure files are present)."  # check this is skipped if no data
        )
        user_warnings = [warning for warning in w if warning.category is UserWarning]
        assert len(user_warnings) == 2  # No Int_Cd_2_+1 data and parsing not possible
        assert (
            f"Energies could not be parsed for defect 'Int_Cd_2_+1' in '{self.VASP_CDTE_DATA_DIR}'. If"
            " these directories are correct, check calculations have converged, and that distortion"
            " subfolders match ShakeNBreak naming (e.g. Bond_Distortion_xxx, Rattled, Unperturbed)"
            in str(user_warnings[0].message)
        )
        assert f"Path {self.VASP_CDTE_DATA_DIR}/Int_Cd_2_+1/Int_Cd_2_+1.yaml does not exist" in str(
            user_warnings[1].message
        )

        assert len(low_energy_defects_dict) == 1
        assert "vac_1_Cd" in low_energy_defects_dict
        assert len(low_energy_defects_dict["vac_1_Cd"]) == 1
        assert low_energy_defects_dict["vac_1_Cd"][0]["charges"] == [0]
        np.testing.assert_almost_equal(
            low_energy_defects_dict["vac_1_Cd"][0]["energy_diffs"],
            [-0.7551820700000178],
        )
        assert low_energy_defects_dict["vac_1_Cd"][0]["bond_distortions"] == [-0.55]
        assert low_energy_defects_dict["vac_1_Cd"][0]["structures"] == [self.V_Cd_minus_0pt55_structure]
        assert low_energy_defects_dict["vac_1_Cd"][0]["excluded_charges"] == set()

        # test verbose=False output:
        with patch("builtins.print") as mock_print:
            low_energy_defects_dict = energy_lowering_distortions.get_energy_lowering_distortions(
                self.defect_charges_dict, self.VASP_CDTE_DATA_DIR, verbose=False
            )  # same call as before, just with verbose=False
            mock_print.assert_not_called_with(
                "vac_1_Cd_0: Energy difference between minimum, found with -0.55 bond distortion, "
                "and unperturbed: -0.76 eV."
            )
            mock_print.assert_not_called_with(
                "vac_1_Cd_-2: Energy difference between minimum, found with -0.35 bond distortion, "
                "and unperturbed: -0.20 eV."
            )

        # test min_e_diff kwarg:
        with patch("builtins.print") as mock_print, warnings.catch_warnings(record=True) as w:
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            low_energy_defects_dict = energy_lowering_distortions.get_energy_lowering_distortions(
                self.defect_charges_dict, self.VASP_CDTE_DATA_DIR, min_e_diff=0.8
            )
            mock_print.assert_any_call("\nvac_1_Cd")
            mock_print.assert_any_call(
                "No energy lowering distortion with energy difference greater "
                "than min_e_diff = 0.80 eV found for vac_1_Cd "
                "with charge 0."
            )
            mock_print.assert_any_call(
                "No energy lowering distortion with energy difference greater "
                "than min_e_diff = 0.80 eV found for vac_1_Cd "
                "with charge -1."
            )
            mock_print.assert_any_call("\nInt_Cd_2")
            user_warnings = [warning for warning in w if warning.category is UserWarning]
            assert len(user_warnings) == 2  # No Int_Cd_2_+1 data and parsing not possible
            assert (
                f"Energies could not be parsed for defect 'Int_Cd_2_+1' in '{self.VASP_CDTE_DATA_DIR}'. If"
                " these directories are correct, check calculations have converged, and that distortion"
                " subfolders match ShakeNBreak naming (e.g. Bond_Distortion_xxx, Rattled, Unperturbed)"
                in str(user_warnings[0].message)
            )
            assert f"Path {self.VASP_CDTE_DATA_DIR}/Int_Cd_2_+1/Int_Cd_2_+1.yaml does not exist" in str(
                user_warnings[1].message
            )
            assert low_energy_defects_dict == {}

        # test behaviour with two _different_ energy lowering distortions for two
        # different charge states, and thus also testing structure matching
        # routines: use relaxed -20.0% distorted V_Cd structure for all fake
        # V_Cd_1 and V_Cd_2 directories, to test that structure matching should
        # match with V_Cd_0 Unperturbed first (i.e. starts with unperturbed,
        # then rattled, then distortions
        for fake_distortion_dir in ["Bond_Distortion_-7.5%", "Unperturbed"]:
            os.mkdir(f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-1/{fake_distortion_dir}")
            shutil.copyfile(
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_-20.0%/CONTCAR",
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-1/{fake_distortion_dir}/CONTCAR",
            )

        for fake_distortion_dir in ["Bond_Distortion_-35.0%", "Unperturbed"]:
            os.mkdir(f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-2/{fake_distortion_dir}")
            shutil.copyfile(
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_-20.0%/CONTCAR",
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-2/{fake_distortion_dir}/CONTCAR",
            )

        with patch("builtins.print") as mock_print:
            low_energy_defects_dict = energy_lowering_distortions.get_energy_lowering_distortions(
                self.defect_charges_dict, self.VASP_CDTE_DATA_DIR
            )  # same call as before
            mock_print.assert_not_called_with(
                "Problem parsing final, low-energy structure for -35.0% bond distortion of "
                f"vac_1_Cd_-2 at {self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-2/Bond_Distortion_-35.0"
                "%. This species will be skipped and will not be included in "
                "low_energy_defects (check relaxation calculation and folder)."
            )
            mock_print.assert_any_call(
                "Ground-state structure found for vac_1_Cd with charges ["
                "-2] has also been found for charge state 0 "
                "(according to structure matching). Adding this charge to "
                "the corresponding entry in low_energy_defects[vac_1_Cd]."
            )
            mock_print.assert_any_call(
                "Ground-state structure found for vac_1_Cd with charges ["
                "-2, 0] has also been found for charge "
                "state -1 (according to structure matching). Adding this "
                "charge to the corresponding entry in low_energy_defects["
                "vac_1_Cd]."
            )
            assert len(low_energy_defects_dict) == 1
            assert "vac_1_Cd" in low_energy_defects_dict
            assert len(low_energy_defects_dict["vac_1_Cd"]) == 2
            assert low_energy_defects_dict["vac_1_Cd"][0]["charges"] == [0]
            np.testing.assert_almost_equal(
                low_energy_defects_dict["vac_1_Cd"][0]["energy_diffs"],
                [-0.7551820700000178],
            )
            assert low_energy_defects_dict["vac_1_Cd"][0]["bond_distortions"] == [-0.55]
            assert low_energy_defects_dict["vac_1_Cd"][0]["structures"] == [
                self.V_Cd_minus_0pt55_structure
            ]
            assert low_energy_defects_dict["vac_1_Cd"][0]["excluded_charges"] == {-1, -2}
            assert low_energy_defects_dict["vac_1_Cd"][1]["charges"] == [-2, 0, -1]
            np.testing.assert_almost_equal(
                low_energy_defects_dict["vac_1_Cd"][1]["energy_diffs"],
                [-0.2, 0.0, 0.0],
            )
            assert low_energy_defects_dict["vac_1_Cd"][1]["bond_distortions"] == [
                -0.35,
                "Unperturbed",
                "Unperturbed",
            ]
            unperturbed_structure = Structure.from_file(
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/Unperturbed/CONTCAR"
            )
            distorted_structure = Structure.from_file(
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_-20.0%/CONTCAR"
            )
            assert low_energy_defects_dict["vac_1_Cd"][1]["structures"] == [
                distorted_structure,
                unperturbed_structure,
                distorted_structure,
            ]
            assert low_energy_defects_dict["vac_1_Cd"][1]["excluded_charges"] == set()

        # test case where the _same_ non-spontaneous energy lowering distortion
        # was found for two different charge states
        V_Cd_1_dict_w_distortion = {
            "distortions": {-0.075: -206.700},
            "Unperturbed": -205.800,
        }
        dumpfn(
            V_Cd_1_dict_w_distortion,
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/vac_1_Cd_-1.yaml"),
        )
        with patch("builtins.print") as mock_print:
            low_energy_defects_dict = energy_lowering_distortions.get_energy_lowering_distortions(
                self.defect_charges_dict, self.VASP_CDTE_DATA_DIR
            )  # same call as before
            mock_print.assert_any_call(
                "Low-energy distorted structure for vac_1_Cd_-2 already found with charge states ['-1'], "
                "storing together."
            )
            assert len(low_energy_defects_dict["vac_1_Cd"]) == 2
            assert low_energy_defects_dict["vac_1_Cd"][1]["charges"] == [-1, -2, 0]
            np.testing.assert_almost_equal(
                low_energy_defects_dict["vac_1_Cd"][1]["energy_diffs"],
                [-0.9, -0.2, 0.0],
            )
            assert low_energy_defects_dict["vac_1_Cd"][1]["bond_distortions"] == [
                -0.075,
                -0.35,
                "Unperturbed",
            ]
            unperturbed_structure = Structure.from_file(
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/Unperturbed/CONTCAR"
            )
            distorted_structure = Structure.from_file(
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_-20.0%/CONTCAR"
            )
            assert low_energy_defects_dict["vac_1_Cd"][1]["structures"] == [
                distorted_structure,
                distorted_structure,
                unperturbed_structure,
            ]
            assert low_energy_defects_dict["vac_1_Cd"][1]["excluded_charges"] == set()
        # all print messages and potential structure matching outcomes in
        # `get_energy_lowering_distortions` have now been tested in the above code

        # test min_dist kwarg:
        low_energy_defects_dict = energy_lowering_distortions.get_energy_lowering_distortions(
            self.defect_charges_dict, self.VASP_CDTE_DATA_DIR, min_dist=0.01
        )  # same call as before, but with min_dist
        assert len(low_energy_defects_dict["vac_1_Cd"]) == 2
        assert low_energy_defects_dict["vac_1_Cd"][1]["charges"] == [
            -1,
            -2,
            0,
        ]  # still matches 0, but not with unperturbed
        np.testing.assert_almost_equal(
            low_energy_defects_dict["vac_1_Cd"][1]["energy_diffs"],
            [-0.9, -0.2, -0.0033911100000239003],
        )
        assert low_energy_defects_dict["vac_1_Cd"][1]["bond_distortions"] == [-0.075, -0.35, 0.0]
        zero_rattled_structure = Structure.from_file(
            f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_0.0%/CONTCAR"
        )
        distorted_structure = Structure.from_file(
            f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_-20.0%/CONTCAR"
        )
        assert low_energy_defects_dict["vac_1_Cd"][1]["structures"] == [
            distorted_structure,
            distorted_structure,
            zero_rattled_structure,
        ]
        assert low_energy_defects_dict["vac_1_Cd"][1]["excluded_charges"] == set()

        # test stol kwarg:
        with warnings.catch_warnings(record=True) as w:
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            low_energy_defects_dict = energy_lowering_distortions.get_energy_lowering_distortions(
                self.defect_charges_dict, self.VASP_CDTE_DATA_DIR, stol=0.01
            )  # same call as before, but with stol
            # no data parsed from Int_Cd_2_+1 (1)
            for warning in w:
                assert warning.category is UserWarning

        # test no defects specified and write_input_files = True
        for fake_distortion_dir in ["Bond_Distortion_-7.5%", "Unperturbed"]:
            if not os.path.exists(f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-1/{fake_distortion_dir}"):
                os.mkdir(f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-1/{fake_distortion_dir}")
            shutil.copyfile(
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_-20.0%/CONTCAR",
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-1/{fake_distortion_dir}/CONTCAR",
            )
        for fake_distortion_dir in ["Bond_Distortion_-35.0%", "Unperturbed"]:
            if not os.path.exists(f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-2/{fake_distortion_dir}"):
                os.mkdir(f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-2/{fake_distortion_dir}")
            shutil.copyfile(
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_-20.0%/CONTCAR",
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-2/{fake_distortion_dir}/CONTCAR",
            )
        low_energy_defects_dict = energy_lowering_distortions.get_energy_lowering_distortions(
            output_path=self.VASP_CDTE_DATA_DIR,
            write_input_files=True,
        )
        assert os.path.exists(
            f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-1/Bond_Distortion_-55.0%_from_0/POSCAR"
        )

    def test_get_energy_lowering_distortions_no_energies_file(self):
        """Test that `io.parse_energies()` is called fine if no energies file present."""
        defect = "v_Ti_0"
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        low_energy_defects_dict = energy_lowering_distortions.get_energy_lowering_distortions(
            {"v_Ti": [0]}, self.EXAMPLE_RESULTS
        )
        assert len(low_energy_defects_dict["v_Ti"]) == 1
        energies = loadfn(f"{self.EXAMPLE_RESULTS}/{defect}/{defect}.yaml")
        test_energies = {
            "distortions": {
                -0.4: -1176.28458753,
            },
            "Unperturbed": -1173.02056574,
        }  # Using dictionary here (rather than file/string), because parsing order is difference
        # on github actions
        assert test_energies == energies
        [
            os.remove(f"{self.EXAMPLE_RESULTS}/{defect}/{file}")
            for file in os.listdir(f"{self.EXAMPLE_RESULTS}/{defect}")
            if os.path.isfile(f"{self.EXAMPLE_RESULTS}/{defect}/{file}")
        ]

    def test_get_energy_lowering_distortions_rattle_too_large(self):
        """Test warning when all rattled distortions >0.1 eV higher energy than unperturbed."""
        failing_V_Cd_1_dict = {
            "distortions": {-0.5: -205.650, 0.0: -205.600, 0.5: -205.500},
            "Unperturbed": -205.800,
        }
        dumpfn(
            failing_V_Cd_1_dict,
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/vac_1_Cd_-1.yaml"),
        )
        with patch("builtins.print") as mock_print, warnings.catch_warnings(record=True) as w:
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            energy_lowering_distortions.get_energy_lowering_distortions(
                self.defect_charges_dict, self.VASP_CDTE_DATA_DIR
            )
            mock_print.assert_any_call("\nvac_1_Cd")
            mock_print.assert_any_call(
                "vac_1_Cd_0: Energy difference between minimum, found with -0.55 bond distortion, "
                "and unperturbed: -0.76 eV."
            )
            mock_print.assert_any_call(
                "Energy lowering distortion found for vac_1_Cd with charge 0. Adding to "
                "low_energy_defects dictionary."
            )
            mock_print.assert_not_called_with(
                "No energy lowering distortion with energy difference greater than min_e_diff = "
                "0.05 eV found for vac_1_Cd with charge -1."
            )
            mock_print.assert_any_call(
                "vac_1_Cd_-2: Energy difference between minimum, found with -0.35 bond distortion, "
                "and unperturbed: -0.20 eV."
            )
            mock_print.assert_any_call(
                "Problem parsing final, low-energy structure for -0.35 bond distortion of "
                f"vac_1_Cd_-2 at {self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-2/Bond_Distortion_-35.0"
                "%. This species will be skipped and will not be included in "
                "low_energy_defects (check relaxation calculation and folder)."
            )
            mock_print.assert_any_call("\nInt_Cd_2")
            mock_print.assert_any_call(
                "No data parsed for Int_Cd_2_+1. This species will be skipped and will not be "
                "included in the low_energy_defects charge state lists (and so energy lowering "
                "distortions found for other charge states will not be applied for this species)."
            )
            mock_print.assert_not_called_with(
                "No energy lowering distortion with energy difference greater "
                "than min_e_diff = 0.05 eV found for Int_Cd_2 "
                "with charge -1."
            )
            mock_print.assert_any_call("\nComparing and pruning defect structures across charge states...")
            mock_print.assert_any_call(
                "Problem parsing structures for vac_1_Cd_-1. This species will be skipped and will "
                "not be included in low_energy_defects (check relaxation folders with output "
                "structure files are present)."  # check this is skipped if no data
            )
            user_warnings = [warning for warning in w if warning.category is UserWarning]
            assert len(user_warnings) == 3  # No Int_Cd_2_+1 data (2) and too large rattle warnings

            warning_message = (
                "All distortions for vac_1_Cd with charge -1 are >0.1 eV higher energy than "
                "unperturbed, indicating problems with the relaxations. You should first check if the "
                "calculations finished ok for this defect species and if this defect charge state is "
                "reasonable (often this is the result of an unreasonable charge state). If both checks "
                "pass, you likely need to adjust the `stdev` rattling parameter (can occur for "
                "hard/ionic/magnetic materials); see "
                "https://shakenbreak.readthedocs.io/en/latest/Tips.html#hard-ionic-magnetic-materials\n"
                "This often indicates a complex PES with multiple minima, thus energy-lowering "
                "distortions particularly likely, so important to test with reduced `stdev`!"
            )
            assert any(str(warning.message) == warning_message for warning in user_warnings)

    def test_get_energy_lowering_distortions_metastable(self):
        """Test get_energy_lowering_distortions() function when
        metastable = True.
        """
        # Add fake, metastable distortion to vac_1_Cd_0
        defect = "vac_1_Cd_0"
        shutil.copy(  # keep copy of orginal file
            f"{self.VASP_CDTE_DATA_DIR}/{defect}/{defect}.yaml",
            f"{self.VASP_CDTE_DATA_DIR}/{defect}/{defect}_original.yaml",
        )
        fake_yaml = {
            "distortions": {
                -0.6: -206.47819802,
                -0.5: -206.47792034,
                -0.4: -206.47792034,
                -0.3: -206.47774362,
                -0.2: -205.72671967,
                -0.1: -206.0000000,  # Fake!
                0.0: -205.72650569,
                0.1: -205.72648352,
                0.2: -205.72671967,
                0.3: -205.72671967,
                0.4: -205.72671967,
                0.5: -205.72671967,
                0.6: -205.72671967,
            },
            "Unperturbed": -205.72311458,
        }
        dumpfn(fake_yaml, f"{self.VASP_CDTE_DATA_DIR}/{defect}/{defect}.yaml")
        # Add fake, unique structure for -0.1 distortion to vac_1_Cd_0
        shutil.copy(  # keep copy of orginal file
            f"{self.VASP_CDTE_DATA_DIR}/{defect}/Bond_Distortion_-10.0%/CONTCAR",
            f"{self.VASP_CDTE_DATA_DIR}/{defect}/Bond_Distortion_-10.0%/CONTCAR_original",
        )
        struct = Structure.from_file(f"{self.VASP_CDTE_DATA_DIR}/{defect}/Bond_Distortion_-10.0%/CONTCAR")
        struct_rattled = rattle(struct, stdev=0.35)
        struct_rattled.to(
            fmt="POSCAR",
            filename=f"{self.VASP_CDTE_DATA_DIR}/{defect}/Bond_Distortion_-10.0%/CONTCAR",
        )

        defect_charges_dict = {
            "vac_1_Cd": [
                0,
                -1,
            ],
        }
        low_energy_defects_met = energy_lowering_distortions.get_energy_lowering_distortions(
            defect_charges_dict,
            output_path=self.VASP_CDTE_DATA_DIR,
            metastable=True,
        )
        assert len(low_energy_defects_met["vac_1_Cd"]) == 2
        metastable_entry = {
            "charges": [0],
            "structures": [struct_rattled],
            "energy_diffs": [-0.28],
            "bond_distortions": [-0.1],
            "excluded_charges": set(),
        }
        assert metastable_entry == low_energy_defects_met["vac_1_Cd"][1]

        # Remove fake files and restore original ones
        shutil.move(
            f"{self.VASP_CDTE_DATA_DIR}/{defect}/{defect}_original.yaml",
            f"{self.VASP_CDTE_DATA_DIR}/{defect}/{defect}.yaml",
        )
        shutil.move(
            f"{self.VASP_CDTE_DATA_DIR}/{defect}/Bond_Distortion_-10.0%/CONTCAR_original",
            f"{self.VASP_CDTE_DATA_DIR}/{defect}/Bond_Distortion_-10.0%/CONTCAR",
        )

    def test_get_energy_lowering_distortions_with_already_imported_strucs(self):
        """Test behaviour when imported structures ('Rattled_from_+1',
        Bond_Distortion_10.0%_from_+2 etc.) are present.
        """
        fake_energies_dict = {
            "distortions": {
                -0.5: -205.650,
                0.0: -205.600,
                0.5: -205.500,
                "40.0%_from_0": -205.400,
                "Rattled_from_-2": -205.950,
                "Rattled": -205.500,
            },  # rattled from 1 lowest energy
            "Unperturbed": -205.800,
        }
        dumpfn(
            fake_energies_dict,
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/vac_1_Cd_-1.yaml"),
        )
        os.mkdir(os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/Rattled_from_-2"))
        os.mkdir(os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/Rattled"))
        shutil.copy(
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_0/Bond_Distortion_0.0%/CONTCAR"),
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/Rattled_from_-2/CONTCAR"),
        )
        shutil.copy(
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_0/Bond_Distortion_0.0%/CONTCAR"),
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/Rattled/CONTCAR"),
        )
        os.mkdir(os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-2/Rattled"))
        shutil.copy(
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_0/Bond_Distortion_-55.0%/CONTCAR"),
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-2/Rattled/CONTCAR"),
        )
        # structure doesn't match Rattled_from_-2, but still shouldn't be added to
        # excluded_charges (to test imported structure) for -2 vacancy (because it (apparently)
        # originally came from -2)
        V_Cd_2_dict = {"distortions": {"Rattled": -206.000}, "Unperturbed": -205.800}
        dumpfn(
            V_Cd_2_dict,
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-2/vac_1_Cd_-2.yaml"),
        )

        with patch("builtins.print") as mock_print:
            low_energy_defects_dict = energy_lowering_distortions.get_energy_lowering_distortions(
                {
                    "vac_1_Cd": [-1, -2],
                },
                self.VASP_CDTE_DATA_DIR,
            )
        mock_print.assert_any_call("\nvac_1_Cd")
        mock_print.assert_any_call(
            "vac_1_Cd_-1: Energy difference between minimum, found with Rattled_from_-2 bond "
            "distortion, and unperturbed: -0.15 eV."
        )
        mock_print.assert_any_call(
            "Energy lowering distortion found for vac_1_Cd with charge -1. Adding to "
            "low_energy_defects dictionary."
        )
        mock_print.assert_any_call(
            "vac_1_Cd_-2: Energy difference between minimum, found with "
            "Rattled bond distortion, and unperturbed: -0.20 eV."
        )

        # "has also been found" not in any mock_print call (i.e. Rattled_from_-2 in
        # `vac_1_Cd_-1` directory not compared to Rattled in `vac_1_Cd_-2` directory)
        assert not any("has also been found" in str(call) for call in mock_print.call_args_list)
        assert len(low_energy_defects_dict) == 1  # only vac_1_Cd
        assert "vac_1_Cd" in low_energy_defects_dict
        assert len(low_energy_defects_dict["vac_1_Cd"]) == 2  # different -1 and -2
        # structures
        assert low_energy_defects_dict["vac_1_Cd"][0]["charges"] == [-1]
        np.testing.assert_almost_equal(
            low_energy_defects_dict["vac_1_Cd"][0]["energy_diffs"],
            [-0.15],
        )
        assert low_energy_defects_dict["vac_1_Cd"][0]["bond_distortions"] == ["Rattled_from_-2"]
        assert low_energy_defects_dict["vac_1_Cd"][0]["excluded_charges"] == set()  # no -1 or -2
        assert low_energy_defects_dict["vac_1_Cd"][1]["excluded_charges"] == {
            -1
        }  # -1 in the -2 dict but not other way around

        # test other ordering (-2 then -3 rather than -1 then -2)
        shutil.move(
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1"),
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-3"),
        )
        shutil.move(
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-3/vac_1_Cd_-1.yaml"),
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-3/vac_1_Cd_-3.yaml"),
        )
        with patch("builtins.print") as mock_print:
            low_energy_defects_dict = energy_lowering_distortions.get_energy_lowering_distortions(
                {
                    "vac_1_Cd": [-2, -3],
                },
                self.VASP_CDTE_DATA_DIR,
            )
        mock_print.assert_any_call("\nvac_1_Cd")
        mock_print.assert_any_call(
            "vac_1_Cd_-3: Energy difference between minimum, found with Rattled_from_-2 bond "
            "distortion, and unperturbed: -0.15 eV."
        )
        # "has also been found" not in any mock_print call (i.e. Rattled_from_-2 in
        # `vac_1_Cd_-1`directory not compared to Rattled in `vac_1_Cd_-2` directory)
        assert not any("has also been found" in str(call) for call in mock_print.call_args_list)
        assert len(low_energy_defects_dict) == 1  # only vac_1_Cd
        assert "vac_1_Cd" in low_energy_defects_dict
        assert len(low_energy_defects_dict["vac_1_Cd"]) == 2  # different -3 and -2
        # structures
        assert low_energy_defects_dict["vac_1_Cd"][0]["charges"] == [-2]
        np.testing.assert_almost_equal(
            low_energy_defects_dict["vac_1_Cd"][0]["energy_diffs"],
            [-0.2],
        )
        assert low_energy_defects_dict["vac_1_Cd"][0]["bond_distortions"] == ["Rattled"]
        assert low_energy_defects_dict["vac_1_Cd"][0]["excluded_charges"] == {
            -3
        }  # -3 in the -2 dict but not other way around
        assert low_energy_defects_dict["vac_1_Cd"][1]["excluded_charges"] == set()

    def test_compare_struct_to_distortions(self):
        # test case where matching distortion is "Rattled_from_..."
        fake_energies_dict = {
            "distortions": {
                "Rattled_from_+1": -205.950,
                "Rattled": -205.500,
            },  # rattled from 1 lowest energy
            "Unperturbed": -205.800,
        }
        dumpfn(
            fake_energies_dict,
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/vac_1_Cd_-1.yaml"),
        )
        os.mkdir(os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/Rattled_from_+1"))
        os.mkdir(os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/Rattled"))
        os.mkdir(os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/Unperturbed"))
        shutil.copy(
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_0/Bond_Distortion_-55.0%/CONTCAR"),
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/Rattled_from_+1/CONTCAR"),
        )
        shutil.copy(
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_0/Bond_Distortion_-10.0%/CONTCAR"),
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/Rattled/CONTCAR"),
        )
        shutil.copy(
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_0/Unperturbed/CONTCAR"),
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/Unperturbed/CONTCAR"),
        )

        comparison_results = energy_lowering_distortions.compare_struct_to_distortions(
            distorted_struct=self.V_Cd_minus_0pt55_structure,
            defect_species="vac_1_Cd_-1",
            output_path=self.VASP_CDTE_DATA_DIR,
        )
        assert comparison_results[0]
        assert comparison_results[1] == self.V_Cd_minus_0pt55_structure
        np.testing.assert_almost_equal(comparison_results[2], -0.15)
        assert comparison_results[3] == "Rattled_from_+1"

    def test_write_retest_inputs(self):
        """Test write_retest_inputs()."""
        for fake_distortion_dir in ["Bond_Distortion_-7.5%", "Unperturbed"]:
            if not os.path.exists(f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-1/{fake_distortion_dir}"):
                os.mkdir(f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-1/{fake_distortion_dir}")
            shutil.copyfile(
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_-20.0%/CONTCAR",
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-1/{fake_distortion_dir}/CONTCAR",
            )
        for fake_distortion_dir in ["Bond_Distortion_-35.0%", "Unperturbed"]:
            if not os.path.exists(f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-2/{fake_distortion_dir}"):
                os.mkdir(f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-2/{fake_distortion_dir}")
            shutil.copyfile(
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_-20.0%/CONTCAR",
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-2/{fake_distortion_dir}/CONTCAR",
            )
        # test case where the _same_ non-spontaneous energy lowering distortion was found for two
        # different charge states
        V_Cd_1_txt_w_distortion = {
            "distortions": {-0.075: -206.700},
            "Unperturbed": -205.800,
        }
        dumpfn(
            V_Cd_1_txt_w_distortion,
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/vac_1_Cd_-1.yaml"),
        )

        low_energy_defects_dict = energy_lowering_distortions.get_energy_lowering_distortions(
            self.defect_charges_dict, self.VASP_CDTE_DATA_DIR
        )
        with patch("builtins.print") as mock_print:
            with warnings.catch_warnings(record=True) as w:
                energy_lowering_distortions.write_retest_inputs(
                    low_energy_defects=low_energy_defects_dict,
                    output_path=self.VASP_CDTE_DATA_DIR,
                )
            mock_print.assert_any_call(
                "Writing low-energy distorted structure to"
                f" {self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-1/Bond_Distortion_-55.0%_from_0"
            )
            mock_print.assert_any_call(
                "Writing low-energy distorted structure to"
                f" {self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-2/Bond_Distortion_-55.0%_from_0"
            )
            assert self.V_Cd_minus_0pt55_structure == Structure.from_file(
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-1/Bond_Distortion_-55.0%_from_0/POSCAR"
            )

        assert any(
            "Subfolders with VASP input files (['INCAR', 'KPOINTS', 'POTCAR'] not found in "
            f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-1, so just writing distorted POSCAR file to "
            f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-1/Bond_Distortion_-55.0%_from_0 directory."
            in str(warning.message)
            for warning in w
        )
        assert any(
            "Subfolders with VASP input files (['INCAR', 'KPOINTS', 'POTCAR'] not found in "
            f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-2, so just writing distorted POSCAR file to "
            f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_-2/Bond_Distortion_-55.0%_from_0 directory."
            in str(warning.message)
            for warning in w
        )

        # Test for copying over VASP input files (INCAR, KPOINTS and (empty)
        # POTCAR files)
        if_present_rm(os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/Bond_Distortion_-55.0%_from_0"))
        if not os.path.exists(os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/Unperturbed/")):
            os.mkdir(os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/Unperturbed"))
        # Write VASP input files to Unperturbed directory
        with open(os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/Unperturbed/INCAR"), "w") as fp:
            incar = "NCORE = 12\nISYM = 0\nIBRION = 2\n"
            fp.write(incar)
        with open(
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/Unperturbed/KPOINTS"),
            "w",
        ) as fp:
            kpoints = "0\nGamma\n1 1 1\n0.00   0.00   0.00\n"
            fp.write(kpoints)
        with open(os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_-1/Unperturbed/POTCAR"), "w") as fp:
            potcar = " "
            fp.write(potcar)  # empty POTCAR file

        # Test if VASP input files are copied over
        low_energy_defects_dict = energy_lowering_distortions.get_energy_lowering_distortions(
            output_path=self.VASP_CDTE_DATA_DIR
        )
        energy_lowering_distortions.write_retest_inputs(
            low_energy_defects=low_energy_defects_dict,
            output_path=self.VASP_CDTE_DATA_DIR,
        )
        for filename, file_string in [
            ("KPOINTS", kpoints),
            ("INCAR", incar),
            ("POTCAR", potcar),
        ]:
            assert os.path.exists(
                os.path.join(
                    self.VASP_CDTE_DATA_DIR, f"vac_1_Cd_-1/Bond_Distortion_-55.0%_from_0/{filename}"
                )
            )
            with open(
                os.path.join(
                    self.VASP_CDTE_DATA_DIR,
                    f"vac_1_Cd_-1/Bond_Distortion_-55.0%_from_0/{filename}",
                ),
            ) as fp:
                assert fp.read() == file_string

        # Test CP2K input files
        for i in os.listdir(self.VASP_CDTE_DATA_DIR):
            if i.startswith("vac_1_Cd") and os.path.isdir(os.path.join(self.VASP_CDTE_DATA_DIR, i)):
                shutil.copytree(
                    os.path.join(self.VASP_CDTE_DATA_DIR, i),
                    os.path.join(self.CP2K_DATA_DIR, i),
                    dirs_exist_ok=True,
                )
        for filename in ["KPOINTS", "INCAR", "POTCAR"]:
            if_present_rm(os.path.join(self.CP2K_DATA_DIR, f"vac_1_Cd_-1/Unperturbed/{filename}"))
        if_present_rm(os.path.join(self.CP2K_DATA_DIR, "vac_1_Cd_-1/Bond_Distortion_-55.0%_from_0"))
        shutil.copy(
            os.path.join(self.CP2K_DATA_DIR, "vac_1_Cd_0/Bond_Distortion_30.0%/cp2k_input.inp"),
            os.path.join(self.CP2K_DATA_DIR, "vac_1_Cd_-1/Unperturbed/cp2k_input.inp"),
        )  # Copy over CP2K input file
        energy_lowering_distortions.write_retest_inputs(
            low_energy_defects=low_energy_defects_dict,
            output_path=self.CP2K_DATA_DIR,
            code="CP2K",
        )
        assert os.path.exists(
            os.path.join(self.CP2K_DATA_DIR, "vac_1_Cd_-1/Bond_Distortion_-55.0%_from_0/cp2k_input.inp")
        )
        # Check structure
        struct = Structure.from_file(
            os.path.join(
                self.CP2K_DATA_DIR,
                "vac_1_Cd_-1/Bond_Distortion_-55.0%_from_0/structure.cif",
            )
        )
        assert _cached_calculate_atomic_disp(struct, self.V_Cd_minus_0pt55_structure)[0] < 0.01

        # Test copying over Quantum Espresso input files
        shutil.move(  # avoid overwriting yaml file
            f"{self.CP2K_DATA_DIR}/vac_1_Cd_0/test_vac_1_Cd_0.yaml",
            f"{self.CP2K_DATA_DIR}/test_vac_1_Cd_0.yaml",
        )
        for i in os.listdir(self.CP2K_DATA_DIR):
            if i.startswith("vac_1_Cd") and os.path.isdir(os.path.join(self.CP2K_DATA_DIR, i)):
                shutil.copytree(
                    os.path.join(self.CP2K_DATA_DIR, i),
                    os.path.join(self.ESPRESSO_DATA_DIR, i),
                    dirs_exist_ok=True,
                )
        shutil.move(  # restore yaml file
            f"{self.CP2K_DATA_DIR}/test_vac_1_Cd_0.yaml",
            f"{self.CP2K_DATA_DIR}/vac_1_Cd_0/test_vac_1_Cd_0.yaml",
        )
        if_present_rm(os.path.join(self.ESPRESSO_DATA_DIR, "vac_1_Cd_-1/Bond_Distortion_-55.0%_from_0"))
        shutil.copy(
            os.path.join(self.ESPRESSO_DATA_DIR, "vac_1_Cd_0/Bond_Distortion_30.0%/espresso.pwi"),
            os.path.join(self.ESPRESSO_DATA_DIR, "vac_1_Cd_-1/Unperturbed/espresso.pwi"),
        )  # Copy over Quantum Espresso input file
        for filename in [
            "cp2k_input.inp",
        ]:
            if_present_rm(os.path.join(self.ESPRESSO_DATA_DIR, f"vac_1_Cd_-1/Unperturbed/{filename}"))
        energy_lowering_distortions.write_retest_inputs(
            low_energy_defects=low_energy_defects_dict,
            output_path=self.ESPRESSO_DATA_DIR,
            code="espresso",
        )
        assert os.path.exists(
            os.path.join(self.ESPRESSO_DATA_DIR, "vac_1_Cd_-1/Bond_Distortion_-55.0%_from_0/espresso.pwi")
        )
        # Check structure in the input file
        with open(
            os.path.join(
                self.ESPRESSO_DATA_DIR,
                "vac_1_Cd_-1/Bond_Distortion_-55.0%_from_0/espresso.pwi",
            ),
        ) as f:
            atoms = ase.io.espresso.read_espresso_in(f)
        struct = Structure.from_ase_atoms(atoms)
        assert _cached_calculate_atomic_disp(struct, self.V_Cd_minus_0pt55_structure)[0] < 0.01

        # Test copying over FHI-aims input files when the input files are only
        # present in one distortion directory (different from Unperturbed)
        # Test copying over Quantum Espresso input files
        shutil.move(  # avoid overwriting yaml file
            f"{self.ESPRESSO_DATA_DIR}/vac_1_Cd_0/test_vac_1_Cd_0.yaml",
            f"{self.ESPRESSO_DATA_DIR}/test_vac_1_Cd_0.yaml",
        )
        for i in os.listdir(self.ESPRESSO_DATA_DIR):
            if i.startswith("vac_1_Cd") and os.path.isdir(os.path.join(self.ESPRESSO_DATA_DIR, i)):
                shutil.copytree(
                    os.path.join(self.ESPRESSO_DATA_DIR, i),
                    os.path.join(self.FHI_AIMS_DATA_DIR, i),
                    dirs_exist_ok=True,
                )
        shutil.move(  # restore yaml file
            f"{self.ESPRESSO_DATA_DIR}/test_vac_1_Cd_0.yaml",
            f"{self.ESPRESSO_DATA_DIR}/vac_1_Cd_0/test_vac_1_Cd_0.yaml",
        )
        if_present_rm(os.path.join(self.FHI_AIMS_DATA_DIR, "vac_1_Cd_-1/Bond_Distortion_-55.0%_from_0"))
        shutil.copy(
            os.path.join(self.FHI_AIMS_DATA_DIR, "vac_1_Cd_0/Bond_Distortion_30.0%/control.in"),
            os.path.join(self.FHI_AIMS_DATA_DIR, "vac_1_Cd_-1/Bond_Distortion_-7.5%/control.in"),
        )  # Copy over FHI-aims input file
        for filename in [
            "espresso.pwi",
        ]:
            if_present_rm(os.path.join(self.FHI_AIMS_DATA_DIR, f"vac_1_Cd_-1/Unperturbed/{filename}"))
        energy_lowering_distortions.write_retest_inputs(
            low_energy_defects=low_energy_defects_dict,
            output_path=self.FHI_AIMS_DATA_DIR,
            code="FHI-aims",
        )
        assert os.path.exists(
            os.path.join(self.FHI_AIMS_DATA_DIR, "vac_1_Cd_-1/Bond_Distortion_-55.0%_from_0/control.in")
        )
        # Check structure
        struct = read_structure_w_ase(
            os.path.join(
                self.FHI_AIMS_DATA_DIR,
                "vac_1_Cd_-1/Bond_Distortion_-55.0%_from_0/geometry.in",
            )
        )
        assert _cached_calculate_atomic_disp(struct, self.V_Cd_minus_0pt55_structure)[0] < 0.01

        # Test CASTEP input files
        shutil.move(  # avoid overwriting yaml file
            f"{self.FHI_AIMS_DATA_DIR}/vac_1_Cd_0/test_vac_1_Cd_0.yaml",
            f"{self.FHI_AIMS_DATA_DIR}/test_vac_1_Cd_0.yaml",
        )
        for i in os.listdir(self.FHI_AIMS_DATA_DIR):
            if i.startswith("vac_1_Cd") and os.path.isdir(os.path.join(self.FHI_AIMS_DATA_DIR, i)):
                shutil.copytree(
                    os.path.join(self.FHI_AIMS_DATA_DIR, i),
                    os.path.join(self.CASTEP_DATA_DIR, i),
                    dirs_exist_ok=True,
                )
        shutil.move(  # restore yaml file
            f"{self.FHI_AIMS_DATA_DIR}/test_vac_1_Cd_0.yaml",
            f"{self.FHI_AIMS_DATA_DIR}/vac_1_Cd_0/test_vac_1_Cd_0.yaml",
        )
        if_present_rm(os.path.join(self.CASTEP_DATA_DIR, "vac_1_Cd_-1/Bond_Distortion_-55.0%_from_0"))
        shutil.copy(
            os.path.join(self.CASTEP_DATA_DIR, "vac_1_Cd_0/Bond_Distortion_30.0%/castep.param"),
            os.path.join(self.CASTEP_DATA_DIR, "vac_1_Cd_-1/Bond_Distortion_-7.5%/castep.param"),
        )  # Copy over CASTEP input file
        for filename in [
            "control.in",
        ]:
            if_present_rm(
                os.path.join(
                    self.CASTEP_DATA_DIR,
                    f"vac_1_Cd_-1/Bond_Distortion_-7.5%/{filename}",
                )
            )
        energy_lowering_distortions.write_retest_inputs(
            low_energy_defects=low_energy_defects_dict,
            output_path=self.CASTEP_DATA_DIR,
            code="CASTEP",
        )
        assert os.path.exists(
            os.path.join(self.CASTEP_DATA_DIR, "vac_1_Cd_-1/Bond_Distortion_-55.0%_from_0/castep.param")
        )
        # Check structure
        struct = Structure.from_ase_atoms(
            ase.io.read(
                os.path.join(
                    self.CASTEP_DATA_DIR,
                    "vac_1_Cd_-1/Bond_Distortion_-55.0%_from_0/castep.cell",
                )
            )
        )
        assert _cached_calculate_atomic_disp(struct, self.V_Cd_minus_0pt55_structure)[0] < 0.01

    def test_write_groundstate_structure(self):
        """
        Test ``write_groundstate_structure`` with relative / trailing-slash
        ``output_path``, and with defect folders without parseable energies.
        """
        write_gs = energy_lowering_distortions.write_groundstate_structure
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(f"{self.EXAMPLE_RESULTS}/v_Ti_0", f"{tmp}/v_Ti_0")
            with open(f"{tmp}/v_Ti_0/Bond_Distortion_-40.0%/CONTCAR") as f:
                gs_contcar = f.read()  # ground state structure

            for cwd, output_path in [(tmp, "v_Ti_0"), (tmp, "v_Ti_0/"), (f"{tmp}/v_Ti_0", ".")]:
                os.chdir(cwd)
                try:
                    write_gs(all=False, output_path=output_path)
                finally:
                    os.chdir(orig_cwd)
                with open(f"{tmp}/v_Ti_0/groundstate_POSCAR") as f:
                    assert f.read() == gs_contcar
                yaml_files = [file for file in os.listdir(f"{tmp}/v_Ti_0") if file.endswith(".yaml")]
                assert yaml_files == ["v_Ti_0.yaml"]  # not misnamed '..yaml' / '.yaml'
                for file in ["groundstate_POSCAR", "v_Ti_0.yaml"]:
                    os.remove(f"{tmp}/v_Ti_0/{file}")

            # defect folder not found, or no parseable energies (e.g. calculations not yet run): skip
            shutil.copytree(f"{tmp}/v_Ti_0", f"{tmp}/v_Ti_1", ignore=shutil.ignore_patterns("OUTCAR"))
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                write_gs(all=False, output_path=f"{tmp}/v_X_0")
                write_gs(all=False, output_path=f"{tmp}/v_Ti_1")
                write_gs(output_path=tmp)  # all=True
            messages = [str(warning.message) for warning in w]
            assert (
                f"Energies could not be parsed for v_X_0 in {tmp}/v_X_0, skipping this defect species"
                in messages
            )
            assert sum("No energies could be parsed for v_Ti_1" in message for message in messages) == 2
            assert not os.path.exists(f"{tmp}/v_Ti_1/groundstate_POSCAR")
            with open(f"{tmp}/v_Ti_0/groundstate_POSCAR") as f:
                assert f.read() == gs_contcar  # still written for other defects with all=True

    def test_write_retest_inputs_ase(self):
        """Test write_retest_inputs() with code="ase" (charge/spin of the target charge state)."""
        import tempfile

        # Energies (eV) of the fake ase_relaxed.xyz outputs (not used by write_retest_inputs)
        energies = {
            "v_Cd_0": {"Unperturbed": -100.0, "Bond_Distortion_-10.0%": -100.0},
            "v_Cd_+1": {"Unperturbed": -100.0, "Bond_Distortion_-10.0%": -100.0},
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            setup_ase_defect_dirs(tmp_dir, energies)

            # Spin only differs between folders here, to check Unperturbed is used first
            other_input = os.path.join(tmp_dir, "v_Cd_+1", "Bond_Distortion_-10.0%", "input_structure.xyz")
            atoms = ase.io.read(other_input)
            atoms.info["spin"] = 4
            ase.io.write(other_input, atoms, format="extxyz")

            # Structure parsed from the v_Cd_0 output, so it carries its charge (0), spin (1),
            # calc_label and converged flag
            distorted_structure = read_structure_w_ase(
                os.path.join(tmp_dir, "v_Cd_0", "Bond_Distortion_-10.0%", "ase_relaxed.xyz")
            )
            low_energy_defects = {
                "v_Cd": [
                    {
                        "charges": [0],
                        "structures": [distorted_structure],
                        "bond_distortions": [-0.1],
                        "excluded_charges": {1},
                    }
                ]
            }
            energy_lowering_distortions.write_retest_inputs(
                low_energy_defects, output_path=tmp_dir, code="ase"
            )

            new_input = os.path.join(
                tmp_dir, "v_Cd_+1", "Bond_Distortion_-10.0%_from_0", "input_structure.xyz"
            )
            atoms = ase.io.read(new_input)
            # Target charge, new folder name, spin from the target's Unperturbed, and no stale
            # output info
            assert atoms.info == {
                "charge": 1,
                "distortion": "Bond_Distortion_-10.0%_from_0",
                "spin": 2,
            }
            assert "oxi_states" not in atoms.arrays
            # No other files (e.g. the Unperturbed ase_relaxed.xyz output) copied over
            assert os.listdir(os.path.dirname(new_input)) == ["input_structure.xyz"]
            new_structure = Structure.from_ase_atoms(atoms)
            assert _cached_calculate_atomic_disp(new_structure, distorted_structure)[0] < 0.01

            # Target inputs without spin: charge still set, spin left out, with a warning
            for dist_folder in ["Unperturbed", "Bond_Distortion_-10.0%"]:
                input_file = os.path.join(tmp_dir, "v_Cd_+1", dist_folder, "input_structure.xyz")
                atoms = ase.io.read(input_file)
                atoms.info.pop("spin")
                ase.io.write(input_file, atoms, format="extxyz")
            shutil.rmtree(os.path.dirname(new_input))
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                energy_lowering_distortions.write_retest_inputs(
                    low_energy_defects, output_path=tmp_dir, code="ase"
                )
            assert any("spin will not be set" in str(warning.message) for warning in w)
            assert ase.io.read(new_input).info == {
                "charge": 1,
                "distortion": "Bond_Distortion_-10.0%_from_0",
            }

    def test_get_energy_lowering_distortions_ase(self):
        """Test get_energy_lowering_distortions() with code="ase", writing the retest inputs."""
        import tempfile

        # Energies (eV) of the fake ase_relaxed.xyz outputs.
        energies = {
            "v_Cd_0": {
                "Unperturbed": -100.0,
                "Bond_Distortion_-10.0%": -101.0,  # energy-lowering distortion for v_Cd_0 only
                "Bond_Distortion_0.0%": -100.0,
                "Bond_Distortion_10.0%": -100.0,
                "Dimer": -100.0,
            },
            "v_Cd_+1": {
                "Unperturbed": -100.0,
                "Bond_Distortion_-10.0%": -100.0,
                "Bond_Distortion_0.0%": -100.0,
                "Bond_Distortion_10.0%": -100.0,
                "Dimer": -100.0,
            },
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            setup_ase_defect_dirs(tmp_dir, energies)
            low_energy_defects = energy_lowering_distortions.get_energy_lowering_distortions(
                output_path=tmp_dir,
                code="ase",
                write_input_files=True,
            )

            assert list(low_energy_defects) == ["v_Cd"]
            distortion_dict = low_energy_defects["v_Cd"][0]
            assert distortion_dict["charges"] == [0]
            assert distortion_dict["bond_distortions"] == [-0.1]
            assert distortion_dict["excluded_charges"] == {1}
            assert np.isclose(distortion_dict["energy_diffs"][0], -1.0)

            # Retest input written for v_Cd_+1, with its own charge and spin
            new_input = os.path.join(
                tmp_dir, "v_Cd_+1", "Bond_Distortion_-10.0%_from_0", "input_structure.xyz"
            )
            assert ase.io.read(new_input).info == {
                "charge": 1,
                "distortion": "Bond_Distortion_-10.0%_from_0",
                "spin": 2,
            }

    def test_write_groundstate_structure_ase(self):
        """Test write_groundstate_structure() with code="ase" (energies not parsed beforehand)."""
        import tempfile

        # Energies (eV) of the fake ase_relaxed.xyz outputs, with a different ground state for each
        energies = {
            "v_Cd_0": {
                "Unperturbed": -100.0,
                "Bond_Distortion_-10.0%": -101.0,  # ground state
                "Bond_Distortion_10.0%": -100.0,
                "Dimer": -100.0,
            },
            "v_Cd_+1": {
                "Unperturbed": -100.0,
                "Bond_Distortion_-10.0%": -100.0,
                "Bond_Distortion_10.0%": -100.5,  # ground state
                "Dimer": -100.0,
            },
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            setup_ase_defect_dirs(tmp_dir, energies)
            # no filenames/folder: reads ase_relaxed.xyz, writes groundstate_input_structure.xyz
            energy_lowering_distortions.write_groundstate_structure(
                output_path=tmp_dir,
                code="ase",
            )

            # Lowest-energy ase_relaxed.xyz copied for each defect species
            for defect_species, energy in [("v_Cd_0", -101.0), ("v_Cd_+1", -100.5)]:
                groundstate = ase.io.read(
                    os.path.join(tmp_dir, defect_species, "groundstate_input_structure.xyz")
                )
                assert np.isclose(groundstate.get_potential_energy(), energy)
