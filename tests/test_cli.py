"""Tests for the ShakeNBreak command-line interface (``shakenbreak.cli``)."""

import copy
import datetime as dt
import glob
import json
import os
import re
import shutil
import subprocess
import unittest
import warnings
from unittest.mock import patch

import ase.io
import numpy as np
import pandas as pd
import yaml

# Click
from click.testing import CliRunner
from doped.vasp import _test_potcar_functional_choice
from monty.serialization import dumpfn, loadfn

# Pymatgen
from pymatgen.core.structure import Structure
from pymatgen.io.vasp.inputs import Incar, Kpoints, Poscar, Potcar, UnknownPotcarWarning
from test_mlip import lj_calculator

from shakenbreak.cli import snb
from shakenbreak.distortions import rattle
from shakenbreak.input import generate_defect_object

file_path = os.path.dirname(__file__)


def _potcars_available() -> bool:
    """
    Check if the POTCARs are available for the tests (i.e. testing locally).

    If not (testing on GitHub Actions), POTCAR testing will be skipped.
    """
    try:
        _test_potcar_functional_choice("PBE")
        return True
    except ValueError:
        return False


def if_present_rm(path):
    """Remove the file or directory at ``path``, if present."""
    if os.path.exists(path):
        if os.path.isfile(path):
            os.remove(path)
        elif os.path.isdir(path):
            shutil.rmtree(path)


def setup_ase_defect_dirs(tmp_dir, energies):
    """
    Copy the CdTe ASE fixtures (``v_Cd_0``, ``v_Cd_+1``) from ``tests/data/ase/CdTe`` to ``tmp_dir``, add
    spin to their ``input_structure.xyz`` files, and write fake ``ase_relaxed.xyz`` outputs (the input
    structure with energies from ``energies``, as {defect_species: {distortion_folder: energy}}).
    """
    import ase.io
    from ase.calculators.singlepoint import SinglePointCalculator

    spins = {"v_Cd_0": 1, "v_Cd_+1": 2}  # minimum multiplicity for even / odd electron counts
    for defect_species, spin in spins.items():
        defect_dir = os.path.join(tmp_dir, defect_species)
        shutil.copytree(os.path.join(file_path, "data", "ase", "CdTe", defect_species), defect_dir)

        for dist_folder, energy in energies[defect_species].items():
            input_file = os.path.join(defect_dir, dist_folder, "input_structure.xyz")
            atoms = ase.io.read(input_file)
            atoms.info["spin"] = spin
            ase.io.write(input_file, atoms, format="extxyz")

            # Fake relaxed output: same structure, with the given energy and stale output info
            atoms.info.update(converged=True, calc_label="lj:test")
            atoms.calc = SinglePointCalculator(atoms, energy=energy)
            relaxed_file = os.path.join(defect_dir, dist_folder, "ase_relaxed.xyz")
            ase.io.write(relaxed_file, atoms, format="extxyz")


class CLITestCase(unittest.TestCase):
    """Test ShakeNBreak structure distortion helper functions."""

    def _run_cli(self, args, **kwargs):
        """
        Run the CLI with a fresh runner, capture stdout/stderr/warnings, print them, and return them.
        """
        runner = CliRunner()
        kwargs.setdefault("catch_exceptions", False)
        with warnings.catch_warnings(record=True) as w:
            result = runner.invoke(snb, args, **kwargs)
        stdout = getattr(result, "stdout", None)
        if stdout is None:
            stdout = result.output
        stderr = getattr(result, "stderr", None)
        if stderr is None:
            stderr = ""
        if stdout:
            print(stdout)
        if stderr:
            print(stderr)
        for warning in w:
            print(str(warning.message))
        return result, stdout, stderr, w

    def setUp(self):
        os.chdir(file_path)  # where tearDown() cleans up
        self.DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
        self.EXAMPLE_RESULTS = os.path.join(self.DATA_DIR, "example_results")
        self.VASP_DIR = os.path.join(self.DATA_DIR, "vasp")
        self.VASP_CDTE_DATA_DIR = os.path.join(self.DATA_DIR, "vasp/CdTe")
        self.VASP_TIO2_DATA_DIR = os.path.join(self.DATA_DIR, "vasp/vac_1_Ti_0")
        self.CdTe_bulk_struc = Structure.from_file(
            os.path.join(self.VASP_CDTE_DATA_DIR, "CdTe_Bulk_Supercell_POSCAR")
        )
        self.V_Cd_minus0pt5_struc_rattled = Structure.from_file(
            os.path.join(
                self.VASP_CDTE_DATA_DIR,
                "CdTe_V_Cd_-50%_Distortion_Rattled_POSCAR",
            )
        )  # Local rattled
        self.V_Cd_minus0pt5_struc_local_rattled = Structure.from_file(
            os.path.join(
                self.VASP_CDTE_DATA_DIR,
                "CdTe_V_Cd_-50%_Distortion_local_rattle_POSCAR",
            )
        )  # Local rattled
        self.CdTe_distortion_config = os.path.join(self.VASP_CDTE_DATA_DIR, "distortion_config.yml")
        self.V_Cd_minus0pt5_struc_kwarged = Structure.from_file(
            os.path.join(self.VASP_CDTE_DATA_DIR, "CdTe_V_Cd_-50%_Kwarged_POSCAR")
        )
        self.V_Cd_0pt3_local_rattled = Structure.from_file(
            os.path.join(self.VASP_CDTE_DATA_DIR, "CdTe_V_Cd_0_30%_local_rattle_POSCAR")
        )
        self.V_Cd_minus0pt55_CONTCAR_struc = Structure.from_file(
            f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0/Bond_Distortion_-55.0%/CONTCAR"
        )
        self.cdte_doped_defect_dict = loadfn(
            os.path.join(self.VASP_CDTE_DATA_DIR, "CdTe_defects_dict.json")
        )
        self.Int_Cd_2_dict = self.cdte_doped_defect_dict["interstitials"][1]
        self.Int_Cd_2_minus0pt6_struc_rattled = Structure.from_file(
            os.path.join(self.VASP_CDTE_DATA_DIR, "CdTe_Int_Cd_2_-60%_Distortion_Rattled_POSCAR")
        )
        previous_default_rattle_settings = {"stdev": 0.25, "seed": 42}
        self.previous_default_rattle_settings_config = os.path.join(
            os.path.dirname(__file__), "previous_default_rattle_settings.yaml"
        )
        with open(self.previous_default_rattle_settings_config, "w") as fp:
            yaml.dump(previous_default_rattle_settings, fp)  # write to same file
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        warnings.filterwarnings("ignore", category=UnknownPotcarWarning)

        # get example INCAR:
        self.V_Cd_INCAR_file = os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_0/default_INCAR")
        self.V_Cd_INCAR = Incar.from_file(self.V_Cd_INCAR_file)

        # Working folder for the ASE tests (removed in tearDown)
        self.ASE_TEST_DIR = os.path.join(self.DATA_DIR, "ase", "cli_test")
        # Energies (eV) of the fake ase_relaxed.xyz outputs for the ASE tests: the -10% distortion is
        # an energy-lowering distortion for v_Cd_0 only. Energies of exactly 0.0 are skipped by the
        # parser, so -100 eV is used as the baseline
        self.ase_energies = {
            "v_Cd_0": {
                "Unperturbed": -100.0,
                "Bond_Distortion_-10.0%": -101.0,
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

    def tearDown(self):
        os.chdir(os.path.dirname(__file__))
        for i in [
            "SnB_generate_Defect.json",
            "SnB_generate_all_defects_dict.json",
            "distortion_metadata.json",
            "test_config.yml",
            "job_file",
            "previous_default_rattle_settings.yaml",
        ]:
            if_present_rm(i)
        for i in os.listdir("."):
            if "distortion_metadata" in i:
                os.remove(i)
            elif any(
                x in i
                for x in [
                    "Vac_Cd",
                    "Int_Cd",
                    "Wally_McDoodle",
                    "pesky_defects",
                    "vac_1_Cd",
                    "v_Cd",
                    "v_Te",
                    "Cd_i",
                    "_defect_folder",
                    "Te_Cd",
                    "Te_i_Td_Te2.83",
                    "v_Ca",
                ]
            ):
                if_present_rm(i)

        for defect in os.listdir(self.EXAMPLE_RESULTS):
            if os.path.isdir(f"{self.EXAMPLE_RESULTS}/{defect}"):
                [
                    shutil.rmtree(f"{self.EXAMPLE_RESULTS}/{defect}/{dir}")
                    for dir in os.listdir(f"{self.EXAMPLE_RESULTS}/{defect}")
                    if "_from_" in dir or "_residual_" in dir
                ]
                [
                    os.remove(f"{self.EXAMPLE_RESULTS}/{defect}/{file}")
                    for file in os.listdir(f"{self.EXAMPLE_RESULTS}/{defect}")
                    if file.endswith((".png", ".svg"))
                ]
            elif os.path.isfile(f"{self.EXAMPLE_RESULTS}/{defect}"):
                os.remove(f"{self.EXAMPLE_RESULTS}/{defect}")
            if_present_rm(f"{self.EXAMPLE_RESULTS}/{defect}/{defect}.csv")

        for i in os.listdir(f"{self.EXAMPLE_RESULTS}"):
            if any(
                x in i
                for x in [
                    "pesky_defects",
                    "vac_1_Ti_0_defect_folder",
                    "v_Ti_0_defect_folder",
                    "test_groundstate_all",
                    "Te_i_Td_Te2.83",
                    "test_groundstate_only_unp",
                    "v_Ti_+3",
                ]
            ):
                if_present_rm(f"{self.EXAMPLE_RESULTS}/{i}")
        if_present_rm(f"{self.EXAMPLE_RESULTS}/v_Ti_0/Bond_Distortion_20.0%")

        # Remove re-generated files
        folder = "Bond_Distortion_-60.0%_from_0"
        for charge in [-1, -2]:
            if os.path.exists(os.path.join(self.EXAMPLE_RESULTS, f"v_Cd_{charge}", folder)):
                shutil.rmtree(os.path.join(self.EXAMPLE_RESULTS, f"v_Cd_{charge}", folder))
        folder = "Bond_Distortion_20.0%_from_-1"
        for charge in [0, -2]:
            if os.path.exists(os.path.join(self.EXAMPLE_RESULTS, f"v_Cd_{charge}", folder)):
                shutil.rmtree(os.path.join(self.EXAMPLE_RESULTS, f"v_Cd_{charge}", folder))
        if_present_rm(
            os.path.join(self.VASP_CDTE_DATA_DIR, "vac_1_Cd_0/Bond_Distortion_-48.0%_High_Energy")
        )
        if_present_rm(os.path.join(self.EXAMPLE_RESULTS, "vac_1_Cd_0/Bond_Distortion_-48.0%_High_Energy"))
        if_present_rm("Rattled_Bulk_CdTe_POSCAR")
        if_present_rm(self.ASE_TEST_DIR)

        # Remove parsed vac_1_Ti_0 energies file
        if_present_rm(f"{self.EXAMPLE_RESULTS}/v_Ti_0/v_Ti_0.yaml")
        if_present_rm(f"{self.VASP_TIO2_DATA_DIR}/Unperturbed/OUTCAR")
        if_present_rm(f"{self.VASP_TIO2_DATA_DIR}/Unperturbed/OUTCAR_orig")
        if_present_rm(f"{self.VASP_TIO2_DATA_DIR}/Bond_Distortion_-40.0%/OUTCAR")

        files = os.listdir(f"{self.VASP_TIO2_DATA_DIR}/Unperturbed")
        saved_files = [file for file in files if "on" in file and "CAR_" in file]
        for file in saved_files:
            if_present_rm(f"{self.VASP_TIO2_DATA_DIR}/Unperturbed/{file}")

        for i in ["Bond_Distortion_10.0%", "Bond_Distortion_-40.0%", "Unperturbed", ""]:
            if_present_rm(f"{self.VASP_TIO2_DATA_DIR}/{i}/POSCAR")
            if_present_rm(f"{self.VASP_TIO2_DATA_DIR}/{i}/INCAR")
            if_present_rm(f"{self.VASP_TIO2_DATA_DIR}/{i}/job_file")

        if_present_rm(f"{self.VASP_TIO2_DATA_DIR}/Bond_Distortion_20.0%")
        if_present_rm(f"{self.EXAMPLE_RESULTS}/v_Ti_0/Unperturbed/INCAR")

        for i in ["castep", "cp2k", "fhi_aims", "quantum_espresso"]:
            if_present_rm(f"{self.DATA_DIR}/{i}/vac_1_Cd_0/default_INCAR")

        v_Ti_0_distortion_10pct_dir = os.path.join(self.VASP_TIO2_DATA_DIR, "Bond_Distortion_10.0%")
        if os.path.exists(f"{v_Ti_0_distortion_10pct_dir}_High_Energy"):
            os.rename(f"{v_Ti_0_distortion_10pct_dir}_High_Energy", v_Ti_0_distortion_10pct_dir)

        if_present_rm(f"{self.VASP_DIR}/vac_1_Ti_1")
        if os.path.exists(f"{self.VASP_DIR}/v_Ge_s16_0/Bond_Distortion_-60.0%/prev_otcr"):
            shutil.move(
                f"{self.VASP_DIR}/v_Ge_s16_0/Bond_Distortion_-60.0%/prev_otcr",
                f"{self.VASP_DIR}/v_Ge_s16_0/Bond_Distortion_-60.0%/OUTCAR",
            )
        if os.path.exists(f"{self.VASP_DIR}/v_Ge_s16_0/Bond_Distortion_50.0%_High_Energy"):
            os.rename(
                f"{self.VASP_DIR}/v_Ge_s16_0/Bond_Distortion_50.0%_High_Energy",
                f"{self.VASP_DIR}/v_Ge_s16_0/Bond_Distortion_50.0%",
            )

    def copy_v_Ti_OUTCARs(self):
        """
        Copy the OUTCAR files from the `v_Ti_0` `example_results` directory to the `vac_1_Ti_0` `vasp`
        data directory.
        """
        shutil.copyfile(
            f"{self.EXAMPLE_RESULTS}/v_Ti_0/Unperturbed/OUTCAR",
            f"{self.VASP_TIO2_DATA_DIR}/Unperturbed/OUTCAR",
        )
        shutil.copyfile(
            f"{self.EXAMPLE_RESULTS}/v_Ti_0/Bond_Distortion_-40.0%/OUTCAR",
            f"{self.VASP_TIO2_DATA_DIR}/Bond_Distortion_-40.0%/OUTCAR",
        )

    def test_snb_generate(self):
        """
        Implicitly, the `snb-generate` tests also test the functionality of
        `input.identify_defect()`.
        """
        result, _stdout, _stderr, w = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-c 0",
                "--config",
                f"{self.previous_default_rattle_settings_config}",  # previous default
                "-v",
            ],
        )
        print([str(warning.message) for warning in w])  # for debugging
        non_potcar_warnings = [warning for warning in w if "POTCAR" not in str(warning.message)]
        assert not non_potcar_warnings  # no warnings other than POTCAR warnings
        assert result.exit_code == 0
        assert (
            f"Auto site-matching identified {self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR to be type Vacancy"
            " with site Cd at [0.000, 0.000, 0.000]" in result.output
        )
        assert (
            "Oxidation states were not explicitly set, thus have been guessed as {'Cd': 2, 'Te': -2}. If"
            " this is unreasonable you should manually set oxidation_states" in result.output
        )
        assert (
            "Applying ShakeNBreak... Will apply the following bond distortions: ['-0.6', '-0.5', '-0.4',"
            " '-0.3', '-0.2', '-0.1', '0.0', '0.1', '0.2', '0.3', '0.4', '0.5', '0.6', 'Dimer (for"
            " vacancies)']. Then, will rattle with a std dev of 0.25 Angstrom" in result.output
        )
        defect_name = "v_Cd_Td_Te2.83"
        assert f"Defect: {defect_name}" in result.output
        assert "Number of missing electrons in neutral state: 2" in result.output
        assert (
            f"Defect {defect_name} in charge state: 0. Number of distorted neighbours: 2" in result.output
        )
        assert "--Distortion -60.0%" in result.output
        assert (
            "\tDefect Site Index / Frac Coords: [0. 0. 0.]\n            Original Neighbour Distances:"
            " [(2.83, 32, 'Te'), (2.83, 41, 'Te')]\n            Distorted Neighbour Distances:\n\t[(1.13,"
            " 32, 'Te'), (1.13, 41, 'Te')]" in result.output
        )
        assert "--Distortion -40.0%" in result.output
        assert (
            "\tDefect Site Index / Frac Coords: [0. 0. 0.]\n            Original Neighbour Distances:"
            " [(2.83, 32, 'Te'), (2.83, 41, 'Te')]\n            Distorted Neighbour Distances:\n\t[(1.7,"
            " 32, 'Te'), (1.7, 41, 'Te')]" in result.output
        )

        # check if correct files were created:
        V_Cd_Bond_Distortion_folder = f"{defect_name}_0/Bond_Distortion_-50.0%"
        assert os.path.exists(V_Cd_Bond_Distortion_folder)
        V_Cd_minus0pt5_rattled_POSCAR = Poscar.from_file(f"{V_Cd_Bond_Distortion_folder}/POSCAR")
        assert V_Cd_minus0pt5_rattled_POSCAR.comment == "-50.0% N(Distort)=2 ~[0.0,0.0,0.0]"  # default
        assert V_Cd_minus0pt5_rattled_POSCAR.structure == self.V_Cd_minus0pt5_struc_rattled

        kpoints = Kpoints.from_file(f"{V_Cd_Bond_Distortion_folder}/KPOINTS")
        assert kpoints.kpts == [(1, 1, 1)]

        if _potcars_available():
            generated_incar = Incar.from_file(f"{V_Cd_Bond_Distortion_folder}/INCAR")
            assert generated_incar == self.V_Cd_INCAR

            # check if POTCARs have been written:
            potcar = Potcar.from_file(f"{V_Cd_Bond_Distortion_folder}/POTCAR")
            assert set(potcar.as_dict()["symbols"]) == {"Cd", "Te"}

        # Test recognises distortion_metadata.json:
        if_present_rm(f"{defect_name}_0")  # but distortion_metadata.json still present, but different
        result, _, _, w = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-c",
                "0",
            ],
        )  # non-verbose this time
        assert result.exit_code == 0
        assert (  # printed with medium-level verbosity
            "Auto site-matching identified "
            f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR "
            "to be type Vacancy with site Cd at [0.000, 0.000, 0.000]" in result.output
        )
        assert (
            "Oxidation states were not explicitly set, thus have been guessed as {'Cd': 2, 'Te': -2}. If"
            " this is unreasonable you should manually set oxidation_states" in result.output
        )
        assert (
            "Applying ShakeNBreak... Will apply the following bond distortions: ['-0.6', '-0.5', '-0.4',"
            " '-0.3', '-0.2', '-0.1', '0.0', '0.1', '0.2', '0.3', '0.4', '0.5', '0.6', 'Dimer (for"
            " vacancies)']. Then, will rattle with a std dev of 0.28 Angstrom" in result.output
        )
        assert f"Defect: {defect_name}" in result.output
        assert "Number of missing electrons in neutral state: 2" in result.output
        assert (
            f"Defect {defect_name} in charge state: 0. Number of distorted neighbours: 2" in result.output
        )
        assert "--Distortion -60.0%" not in result.output
        assert (
            "\tDefect Site Index / Frac Coords: [0. 0. 0.]\n            Original Neighbour Distances:"
            " [(2.83, 32, 'Te'), (2.83, 41, 'Te')]\n            Distorted Neighbour Distances:\n\t[(1.13,"
            " 32, 'Te'), (1.13, 41, 'Te')]" not in result.output
        )
        current_datetime_wo_minutes = dt.datetime.now().strftime(
            "%Y-%m-%d-%H"
        )  # keep copy of old metadata file
        assert (  # warning and renaming old metadata file as rattle settings differ
            f"There is a previous version of {os.path.join('.', 'distortion_metadata.json')} with "
            f"differences to the current `distortion_metadata`. Will rename old metadata file to "
            f"distortion_metadata_{current_datetime_wo_minutes}"
            # skipping minutes comparison in case this changes between test and check
            in result.output
        )
        assert "Combining old and new metadata in distortion_metadata.json" in result.output
        assert os.path.exists("distortion_metadata.json")
        assert any(f"distortion_metadata_{current_datetime_wo_minutes}" in i for i in os.listdir("."))
        assert (
            "Previous and new metadata show different distortion parameters for v_Cd_Td_Te2.83 in charge "
            f"0. {os.path.join('.', 'distortion_metadata.json')} will only show the new distortion "
            "parameters." in [str(warning.message) for warning in w]
        )
        # check distortion_metadata files:
        new_distortion_metadata = loadfn("distortion_metadata.json")
        assert np.isclose(
            new_distortion_metadata["distortion_parameters"]["mc_rattle_parameters"]["stdev"],
            0.28333683853583164,
        )
        old_distortion_metadata = loadfn(
            next(file for file in os.listdir(".") if current_datetime_wo_minutes in file)
        )
        assert old_distortion_metadata["distortion_parameters"]["mc_rattle_parameters"] == {
            "seed": 42,
            "stdev": 0.25,
        }

        # test rerunning with same settings now gives no warnings / info messages (about
        # distortion_metadata):
        result, _, _, w = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-c",
                "0",
            ],
        )
        print([str(warning.message) for warning in w])  # for debugging
        non_potcar_warnings = [warning for warning in w if "POTCAR" not in str(warning.message)]
        assert len(non_potcar_warnings) == 1  # only overwriting structures warning
        assert "has the same Unperturbed defect structure" in str(non_potcar_warnings[0].message)
        assert result.exit_code == 0
        assert f"Defect: {defect_name}" in result.output
        assert "Number of missing electrons in neutral state: 2" in result.output
        assert (
            f"Defect {defect_name} in charge state: 0. Number of distorted neighbours: 2" in result.output
        )
        assert (  # no warning or renaming old metadata file as rattle settings the same
            "There is a previous version of" not in result.output
        )
        assert "Combining" not in result.output
        # test distortion_metadata file:
        reloaded_distortion_metadata = loadfn("distortion_metadata.json")
        assert len(reloaded_distortion_metadata["defects"]) == 1
        assert len(reloaded_distortion_metadata["defects"]["v_Cd_Td_Te2.83"]["charges"]) == 1
        assert (
            len(
                reloaded_distortion_metadata["defects"]["v_Cd_Td_Te2.83"]["charges"]["0"][
                    "distortion_parameters"
                ]["bond_distortions"]
            )
            == 14
        )  # no duplication of bond distortions
        defect_folder_distortion_metadata = loadfn("v_Cd_Td_Te2.83_0/distortion_metadata.json")
        assert reloaded_distortion_metadata == defect_folder_distortion_metadata

        # test rerunning with same settings but with more charge states, so previous distortion_metadata
        # is a subset of current one, so no warnings / info messages (about distortion_metadata):
        result, _, _, w = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
            ],  # default charge state range
        )
        print([str(warning.message) for warning in w])  # for debugging
        non_potcar_warnings = [warning for warning in w if "POTCAR" not in str(warning.message)]
        assert len(non_potcar_warnings) == 1  # only overwriting structures warning
        assert "has the same Unperturbed defect structure" in str(non_potcar_warnings[0].message)
        assert result.exit_code == 0
        assert f"Defect: {defect_name}" in result.output
        assert "Number of missing electrons in neutral state: 2" in result.output
        assert (
            f"Defect {defect_name} in charge state: -2. Number of distorted neighbours: 0" in result.output
        )
        assert (  # no warning or renaming old metadata file as rattle settings the same
            "There is a previous version of" not in result.output
        )
        assert "Combining" not in result.output
        # test distortion_metadata file:
        reloaded_distortion_metadata = loadfn("distortion_metadata.json")
        assert len(reloaded_distortion_metadata["defects"]) == 1
        assert (
            len(reloaded_distortion_metadata["defects"]["v_Cd_Td_Te2.83"]["charges"]) == 5  # +2 to -2 now
        )
        assert (
            len(
                reloaded_distortion_metadata["defects"]["v_Cd_Td_Te2.83"]["charges"]["0"][
                    "distortion_parameters"
                ]["bond_distortions"]
            )
            == 14
        )  # no duplication of bond distortions
        defect_folder_distortion_metadata = loadfn("v_Cd_Td_Te2.83_0/distortion_metadata.json")
        assert reloaded_distortion_metadata != defect_folder_distortion_metadata
        assert (
            reloaded_distortion_metadata["defects"]["v_Cd_Td_Te2.83"]["charges"]["0"]
            == defect_folder_distortion_metadata["defects"]["v_Cd_Td_Te2.83"]["charges"]["0"]
        )

        # test rerunning with same settings but with less charge states, so new distortion_metadata
        # is a subset of old one, so no warnings / info messages (about distortion_metadata):
        result, _, _, w = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-c",
                "0",
            ],
        )
        print([str(warning.message) for warning in w])  # for debugging
        non_potcar_warnings = [warning for warning in w if "POTCAR" not in str(warning.message)]
        assert len(non_potcar_warnings) == 1  # only overwriting structures warning
        assert "has the same Unperturbed defect structure" in str(non_potcar_warnings[0].message)
        assert result.exit_code == 0
        assert f"Defect: {defect_name}" in result.output
        assert "Number of missing electrons in neutral state: 2" in result.output
        assert (
            f"Defect {defect_name} in charge state: -2. Number of distorted neighbours: 0"
            not in result.output
        )
        assert (  # no warning or renaming old metadata file as rattle settings the same
            "There is a previous version of" not in result.output
        )
        assert "Combining" not in result.output
        # test distortion_metadata file:
        reloaded_distortion_metadata = loadfn("distortion_metadata.json")
        assert len(reloaded_distortion_metadata["defects"]) == 1
        assert (
            len(reloaded_distortion_metadata["defects"]["v_Cd_Td_Te2.83"]["charges"]) == 5
        )  # combined metadata so still has 5 charges
        assert (
            len(
                reloaded_distortion_metadata["defects"]["v_Cd_Td_Te2.83"]["charges"]["0"][
                    "distortion_parameters"
                ]["bond_distortions"]
            )
            == 14
        )  # no duplication of bond distortions
        defect_folder_distortion_metadata = loadfn("v_Cd_Td_Te2.83_0/distortion_metadata.json")
        assert (  # combined metadata so has 5 charges, rather than just neutral
            reloaded_distortion_metadata != defect_folder_distortion_metadata
        )

        # test rerunning with same settings but with different distortion mesh, so combines without warning
        with open("test_config.yml", "w") as fp:
            fp.write("distortion_increment: 0.05")
        result, _, _, w = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-c",
                "0",
                "--config",
                "test_config.yml",
            ],
        )
        print([str(warning.message) for warning in w])  # for debugging
        non_potcar_warnings = [warning for warning in w if "POTCAR" not in str(warning.message)]
        assert len(non_potcar_warnings) == 1  # only overwriting structures warning
        assert "has the same Unperturbed defect structure" in str(non_potcar_warnings[0].message)
        assert result.exit_code == 0
        assert f"Defect: {defect_name}" in result.output
        assert "Number of missing electrons in neutral state: 2" in result.output
        assert (
            f"Defect {defect_name} in charge state: -2. Number of distorted neighbours: 0"
            not in result.output
        )
        assert (  # old metadata file renamed then combined, as distortion mesh differs
            "There is a previous version of" in result.output
        )
        assert "Combining" in result.output
        # test distortion_metadata file:
        reloaded_distortion_metadata = loadfn("distortion_metadata.json")
        assert len(reloaded_distortion_metadata["defects"]) == 1
        assert len(reloaded_distortion_metadata["defects"]["v_Cd_Td_Te2.83"]["charges"]) == 5
        assert (
            len(
                reloaded_distortion_metadata["defects"]["v_Cd_Td_Te2.83"]["charges"]["0"][
                    "distortion_parameters"
                ]["bond_distortions"]
            )
            == 26
        )  # no duplication of bond distortions
        defect_folder_distortion_metadata = loadfn("v_Cd_Td_Te2.83_0/distortion_metadata.json")
        assert reloaded_distortion_metadata != defect_folder_distortion_metadata

        # test defect_index option:
        self.tearDown()
        result, _, _, _ = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-c",
                "0",
                "--defect-index",
                "4",
                "-v",
            ],
        )
        assert result.exit_code == 0
        assert "Auto site-matching" not in result.output
        assert "Oxidation states were not explicitly set" in result.output
        assert "Applying ShakeNBreak..." in result.output
        assert f"Defect: {defect_name}" in result.output
        assert "Number of missing electrons in neutral state: 2" in result.output
        assert (
            f"Defect {defect_name} in charge state: 0. Number of distorted neighbours: 2" in result.output
        )

        wrong_site_V_Cd_dict = {
            "distortion_parameters": {
                "distortion_increment": 0.1,
                "bond_distortions": [
                    -0.6,
                    -0.5,
                    -0.4,
                    -0.3,
                    -0.2,
                    -0.1,
                    0.0,
                    0.1,
                    0.2,
                    0.3,
                    0.4,
                    0.5,
                    0.6,
                    "Dimer (for vacancies)",
                ],
                "local_rattle": False,
                "mc_rattle_parameters": {"stdev": 0.28333683853583164},
            },
            "defects": {
                defect_name: {
                    "unique_site": [0.5, 0.0, 0.0],
                    "charges": {
                        "0": {  # json converts integer strings to keys
                            "num_nearest_neighbours": 2,
                            "distorted_atoms": [
                                [36, "Te"],
                                [45, "Te"],
                            ],
                            "distortion_parameters": {
                                "distortion_increment": 0.1,
                                "bond_distortions": [
                                    -0.6,
                                    -0.5,
                                    -0.4,
                                    -0.3,
                                    -0.2,
                                    -0.1,
                                    0.0,
                                    0.1,
                                    0.2,
                                    0.3,
                                    0.4,
                                    0.5,
                                    0.6,
                                    "Dimer",
                                ],
                                "local_rattle": False,
                                "mc_rattle_parameters": {
                                    "stdev": 0.28333683853583164,
                                },
                            },
                        },
                    },
                }
            },
        }
        # check defects from old metadata file are in new metadata file
        with open("distortion_metadata.json") as metadata_file:
            metadata = json.load(metadata_file)
        print(metadata, wrong_site_V_Cd_dict)  # for debugging
        np.testing.assert_equal(metadata, wrong_site_V_Cd_dict)

        # test warning with defect_coords option but wrong site: (matches Cd site in bulk)
        # using Int_Cd because V_Cd is at (0,0,0) so fractional and Cartesian coordinates the same
        self.tearDown()
        result, _, _, w = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Int_Cd_2_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-c",
                "0",
                "--defect-coords",
                0.0,  # 0.8125,  # actual Int_Cd_2 site
                0.0,  # 0.1875,
                0.0,  # 0.8125,
                "-v",
            ],
        )
        assert result.exit_code == 0
        warning_message = (
            "Coordinates (0.0, 0.0, 0.0) were specified for (auto-determined) interstitial "
            "defect, but there are no extra/missing/different species within a 2.5 Å radius of "
            "this site when comparing bulk and defect structures. If you are trying to "
            "generate non-defect polaronic distortions, please use the distort() and rattle() "
            "functions in shakenbreak.distortions via the Python API. Reverting to auto-site "
            "matching instead."
        )
        assert any(warning.category is UserWarning for warning in w)
        assert any(str(warning.message) == warning_message for warning in w)
        assert "--Distortion -60.0%" in result.output
        defect_site_index = 0
        assert (
            f"\tDefect Site Index / Frac Coords: {defect_site_index}\n            Original Neighbour"
            " Distances: [(2.71, 10, 'Cd'), (2.71, 54, 'Te')]\n            Distorted Neighbour"
            " Distances:\n\t[(1.09, 10, 'Cd'), (1.09, 54, 'Te')]" in result.output
        )
        defect_name = "Cd_i_C3v_Cd2.71"
        assert (
            Structure.from_file(f"{defect_name}_0/Bond_Distortion_-60.0%/POSCAR")
            == self.Int_Cd_2_minus0pt6_struc_rattled
        )

        # test defect_coords working even when slightly off correct site
        self.tearDown()
        result, _, _, w = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Int_Cd_2_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-c",
                "0",
                "--defect-coords",
                0.8,  # 0.8125,  # actual Int_Cd_2 site
                0.15,  # 0.1875,
                0.85,  # 0.8125,
                "-v",
            ],
        )
        assert result.exit_code == 0
        if w:
            # Check no problems in identifying the defect site
            assert not any(str(warning.message) == warning_message for warning in w)
            assert not any("Coordinates" in str(warning.message) for warning in w)

        assert "Auto site-matching" not in result.output
        assert "--Distortion -60.0%" in result.output
        assert (
            f"\tDefect Site Index / Frac Coords: {defect_site_index}\n            Original Neighbour"
            " Distances: [(2.71, 10, 'Cd'), (2.71, 54, 'Te')]\n            Distorted Neighbour"
            " Distances:\n\t[(1.09, 10, 'Cd'), (1.09, 54, 'Te')]" in result.output
        )
        assert (
            Structure.from_file(f"{defect_name}_0/Bond_Distortion_-60.0%/POSCAR")
            == self.Int_Cd_2_minus0pt6_struc_rattled
        )

        # test defect_coords working even when significantly off (~2.2 Å) correct site,
        # with rattled bulk
        self.tearDown()
        rattled_bulk = rattle(self.CdTe_bulk_struc, stdev=0.25, d_min=2.25)  # previous default
        rattled_bulk.to(filename="./Rattled_Bulk_CdTe_POSCAR", fmt="POSCAR")
        result, _, _, w = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Int_Cd_2_POSCAR",
                "-b",
                "Rattled_Bulk_CdTe_POSCAR",
                "-c",
                "0",
                "--defect-coords",
                0.9,  # 0.8125,  # actual Int_Cd_2 site
                0.3,  # 0.1875,
                0.9,  # 0.8125,
                "-v",
            ],
        )
        assert result.exit_code == 0
        if w:
            # Check no problems in identifying the defect site
            # Note this also gives the following UserWarning:
            # Bond_Distortion_-60.0% for defect Int_Cd_mult1 gives an interatomic
            # distance less than 1.0 Å (1.0 Å), which is likely to give explosive forces.
            # Omitting this distortion.
            assert not any("Coordinates" in str(warning.message) for warning in w)

        assert "Auto site-matching" not in result.output
        assert "--Distortion -60.0%" in result.output

        assert (
            f"\tDefect Site Index / Frac Coords: {defect_site_index}\n            Original Neighbour"
            " Distances: [(2.45, 10, 'Cd'), (2.62, 22, 'Cd')]\n            Distorted Neighbour"
            " Distances:\n\t[(0.98, 10, 'Cd'), (1.05, 22, 'Cd')]" in result.output
        )

        # test defect_coords working even when slightly off correct site with V_Cd and rattled bulk
        self.tearDown()
        rattled_bulk = rattle(self.CdTe_bulk_struc, stdev=0.25, d_min=2.25)  # previous default
        rattled_bulk.to(filename="./Rattled_Bulk_CdTe_POSCAR", fmt="POSCAR")
        result, _, _, w = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                "-b",
                "Rattled_Bulk_CdTe_POSCAR",
                "-c",
                "0",
                "--defect-coords",
                0.025,
                0.025,
                0.025,  # close just not quite 0,0,0
                "-v",
            ],
        )
        assert result.exit_code == 0
        if w:
            # Check no problems in identifying the defect site
            assert "Coordinates" not in str(w[0].message)
        assert "--Distortion -60.0%" in result.output
        assert (
            "\tDefect Site Index / Frac Coords: [0.013 0.014 0.004]\n"  # rattled position
            "            Original Neighbour Distances: [(2.33, 41, 'Te'), (2.73, 32, 'Te')]\n"
            "            Distorted Neighbour Distances:\n\t[(0.93, 41, 'Te'), (1.09, 32, 'Te')]"
            in result.output
        )
        assert "Auto site-matching" not in result.output

        # test distortion dict info with defect_coords slightly off correct site with V_Cd
        if_present_rm("distortion_metadata.json")
        result, _, _, w = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-c",
                "0",
                "--defect-coords",
                0.025,
                0.025,
                0.025,  # close just not quite 0,0,0
                "-v",
            ],
        )
        defect_name = "v_Cd_Td_Te2.83"
        assert result.exit_code == 0
        if w:
            # Check no problems in identifying the defect site
            assert "Coordinates" not in str(w[0].message)
        assert "--Distortion -60.0%" in result.output
        assert (
            "\tDefect Site Index / Frac Coords: [0. 0. 0.]\n            Original Neighbour Distances:"
            " [(2.83, 32, 'Te'), (2.83, 41, 'Te')]\n            Distorted Neighbour Distances:\n\t[(1.13,"
            " 32, 'Te'), (1.13, 41, 'Te')]" in result.output
        )
        assert "Auto site-matching" not in result.output
        spec_coords_V_Cd_dict = {
            "distortion_parameters": {
                "distortion_increment": 0.1,
                "bond_distortions": [
                    -0.6,
                    -0.5,
                    -0.4,
                    -0.3,
                    -0.2,
                    -0.1,
                    0.0,
                    0.1,
                    0.2,
                    0.3,
                    0.4,
                    0.5,
                    0.6,
                    "Dimer (for vacancies)",
                ],
                "local_rattle": False,
                "mc_rattle_parameters": {"stdev": 0.28333683853583164},
            },
            "defects": {
                defect_name: {
                    "unique_site": [
                        0.0,
                        0.0,
                        0.0,
                    ],  # matching final site not slightly-off
                    # user input
                    "charges": {
                        "0": {  # json converts integer strings to keys
                            "num_nearest_neighbours": 2,
                            "distorted_atoms": [
                                [32, "Te"],
                                [41, "Te"],
                            ],
                            "distortion_parameters": {
                                "distortion_increment": 0.1,
                                "bond_distortions": [
                                    -0.6,
                                    -0.5,
                                    -0.4,
                                    -0.3,
                                    -0.2,
                                    -0.1,
                                    0.0,
                                    0.1,
                                    0.2,
                                    0.3,
                                    0.4,
                                    0.5,
                                    0.6,
                                    "Dimer",
                                ],
                                "local_rattle": False,
                                "mc_rattle_parameters": {"stdev": 0.28333683853583164},
                            },
                        },
                    },
                }
            },
        }
        # check defects from old metadata file are in new metadata file
        with open("distortion_metadata.json") as metadata_file:
            metadata = json.load(metadata_file)
        np.testing.assert_equal(metadata, spec_coords_V_Cd_dict)

        # test defect ID with tricky DX centre defect
        result, _, _, _ = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_as_1_Te_on_Cd_-2_DX_Relaxed_CONTCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-c 0",
                "-v",
            ],
        )
        assert result.exit_code == 0
        assert (
            "Auto site-matching identified"
            f" {self.VASP_CDTE_DATA_DIR}/CdTe_as_1_Te_on_Cd_-2_DX_Relaxed_CONTCAR to be type Substitution"
            " with site Te at [0.000, 0.000, 0.000]" in result.output
        )
        assert (
            "Oxidation states were not explicitly set, thus have been guessed as {'Cd': 2, 'Te': -2}. If"
            " this is unreasonable you should manually set oxidation_states" in result.output
        )
        assert (
            "Applying ShakeNBreak... Will apply the following bond distortions: ['-0.6', '-0.5', '-0.4',"
            " '-0.3', '-0.2', '-0.1', '0.0', '0.1', '0.2', '0.3', '0.4', '0.5', '0.6', 'Dimer (for"
            " vacancies)']. Then, will rattle with a std dev of 0.28 Angstrom" in result.output
        )
        defect_name = "Te_Cd_Td_Te2.83"
        assert f"Defect: {defect_name}" in result.output
        assert "Number of missing electrons in neutral state: 4" in result.output
        assert (
            f"Defect {defect_name} in charge state: 0. Number of distorted neighbours: 4" in result.output
        )
        assert "--Distortion -60.0%" in result.output
        assert (
            "\tDefect Site Index / Frac Coords: 0\n            Original Neighbour Distances: [(2.83, 33,"
            " 'Te'), (2.83, 42, 'Te'), (2.83, 52, 'Te'), (2.83, 63, 'Te')]\n            Distorted"
            " Neighbour Distances:\n\t[(1.13, 33, 'Te'), (1.13, 42, 'Te'), (1.13, 52, 'Te'), (1.13, 63,"
            " 'Te')]" in result.output
        )

        # test padding functionality:
        # default padding = 1
        result, _, _, _ = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
            ],
        )
        # check print info message:
        # self.assertIn(
        #     "Defect charge states will be set to the range: 0 - {Defect oxidation "
        #     "state}, with a `padding = 1` on either side of this range.",
        #     result.output,
        # )
        defect_name = "v_Cd_Td_Te2.83"
        assert f"Defect: {defect_name}" in result.output
        assert "Number of missing electrons in neutral state: 2" in result.output
        assert (
            f"Defect {defect_name} in charge state: 0. Number of distorted neighbours: 2" in result.output
        )
        assert (
            f"Defect {defect_name} in charge state: -3. Number of distorted neighbours: 1" in result.output
        )
        assert f"Defect {defect_name} in charge state: -4." not in result.output
        assert f"Defect {defect_name} in charge state: +2." not in result.output

        # check if correct files were created:
        assert os.path.exists(f"{defect_name}_-3")
        assert not os.path.exists(f"{defect_name}_+2")
        assert not os.path.exists(f"{defect_name}_-4")

        # test padding explicitly set
        result, _, _, _ = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-p",
                "4",
            ],
        )
        # check print info message:
        assert (
            "Defect charge states will be set to the range: 0 - {Defect oxidation state}, with a `padding"
            " = 4` on either side of this range." in result.output
        )
        assert (
            f"Defect {defect_name} in charge state: -6. Number of distorted neighbours: 4" in result.output
        )
        assert f"Defect {defect_name} in charge state: -7." not in result.output
        assert f"Defect {defect_name} in charge state: +5." not in result.output

        # check if correct files were created:
        assert os.path.exists(f"{defect_name}_-6")
        assert not os.path.exists(f"{defect_name}_+5")
        assert not os.path.exists(f"{defect_name}_-7")

        # test no printed output when verbose=False  (need to provide oxidation states for no output)
        test_yml = """oxidation_states:
          Cd: 2
          Te: -2
        """
        with open("test_config.yml", "w+") as fp:
            fp.write(test_yml)
        result, _, _, _ = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-nv",  # non-verbose
                "--config",
                "test_config.yml",  # to give oxi states for no output
            ],
        )
        print(result.output)  # for debugging
        assert not result.stdout  # no printed output (exclude tqdm in stderr)

    def test_snb_generate_config(self):
        # test config file:
        test_yml = """
distortion_increment: 0.05
stdev: 0.15
d_min: 2.1250262890187375  # 0.75 * 2.8333683853583165
nbr_cutoff: 3.4
n_iter: 3
active_atoms: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
23, 24, 25, 26, 27, 28, 29, 30] # np.arange(0,31)
width: 0.3
max_attempts: 10000
max_disp: 1.0
seed: 20
local_rattle: False
POTCAR_FUNCTIONAL: PBE_52
POTCAR:
  Te: Te_GW"""
        with open("test_config.yml", "w+") as fp:
            fp.write(test_yml)
        result, _, _, _ = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-c 0",
                "-v",
                "--config",
                "test_config.yml",
            ],
        )
        defect_name = "v_Cd_Td_Te2.83"
        assert result.exit_code == 0
        V_Cd_kwarged_POSCAR = Poscar.from_file(f"{defect_name}_0/Bond_Distortion_-50.0%/POSCAR")
        assert V_Cd_kwarged_POSCAR.structure == self.V_Cd_minus0pt5_struc_kwarged
        kpoints = Kpoints.from_file(f"{defect_name}_0/Bond_Distortion_-50.0%/KPOINTS")
        assert kpoints.kpts == [(1, 1, 1)]

        if _potcars_available():
            assert Incar.from_file(f"{defect_name}_0/Bond_Distortion_-50.0%/INCAR") == Incar.from_file(
                self.V_Cd_INCAR_file
            )

            # check if POTCARs have been written:
            potcar = Potcar.from_file(f"{defect_name}_0/Bond_Distortion_-50.0%/POTCAR")
            assert set(potcar.as_dict()["symbols"]) == {"Cd", "Te_GW"}

        test_yml = """
oxidation_states:
  Cd: 3
  Te: -3
        """
        with open("test_config.yml", "w+") as fp:
            fp.write(test_yml)
        result, _, _, _ = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-c 0",
                "--config",
                "test_config.yml",
            ],
        )
        assert result.exit_code == 0
        assert "Auto site-matching identified" in result.output  # medium verbosity
        assert "Oxidation states were not explicitly set" not in result.output
        assert (
            "Applying ShakeNBreak... Will apply the following bond distortions: ['-0.6', '-0.5', '-0.4',"
            " '-0.3', '-0.2', '-0.1', '0.0', '0.1', '0.2', '0.3', '0.4', '0.5', '0.6', 'Dimer (for"
            " vacancies)']. Then, will rattle with a std dev of 0.28 Angstrom" in result.output
        )
        defect_name = "v_Cd_Td_Te2.83"
        assert f"Defect: {defect_name}" in result.output
        assert "Number of missing electrons in neutral state: 3" in result.output
        assert (
            f"Defect {defect_name} in charge state: 0. Number of distorted neighbours: 3" in result.output
        )
        V_Cd_ox3_POSCAR = Poscar.from_file(f"{defect_name}_0/Bond_Distortion_-50.0%/POSCAR")
        assert V_Cd_ox3_POSCAR.structure != self.V_Cd_minus0pt5_struc_local_rattled

        self.tearDown()
        test_yml = """
distortion_increment: 0.25
name: Int_Cd_2
dict_number_electrons_user:
  Int_Cd_2:
    3
distorted_elements:
  Int_Cd_2:
    Cd
local_rattle: False
"""
        with open("test_config.yml", "w+") as fp:
            fp.write(test_yml)

        result, _, _, _ = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Int_Cd_2_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-c",
                "1",
                "--config",
                "test_config.yml",
            ],
        )
        defect_name = "Int_Cd_2"
        assert result.exit_code == 0
        assert "Auto site-matching identified" in result.output  # medium verbosity
        assert "Oxidation states were not explicitly set" in result.output
        assert (
            "Applying ShakeNBreak... Will apply the following bond distortions: ['-0.5', '-0.25', '0.0',"
            " '0.25', '0.5', 'Dimer (for vacancies)']. Then, will rattle with a std dev of 0.28 Angstrom"
            in result.output
        )
        assert f"Defect: {defect_name}" in result.output
        assert "Number of missing electrons in neutral state: 3" in result.output
        assert (
            f"Defect {defect_name} in charge state: +1. Number of distorted neighbours: 4" in result.output
        )

        reduced_Int_Cd_2_dict = self.Int_Cd_2_dict.copy()
        reduced_Int_Cd_2_dict["charges"] = [1]
        kwarged_Int_Cd_2_dict = {
            "distortion_parameters": {
                "distortion_increment": 0.25,
                "bond_distortions": [-0.5, -0.25, 0.0, 0.25, 0.5, "Dimer (for vacancies)"],
                "local_rattle": False,
                "mc_rattle_parameters": {
                    "stdev": 0.28333683853583164,
                },
            },
            "defects": {
                defect_name: {
                    "unique_site": (
                        reduced_Int_Cd_2_dict["bulk_supercell_site"].frac_coords.round(4).tolist()
                    ),
                    "charges": {
                        "1": {  # json converts integer strings to keys
                            "num_nearest_neighbours": 4,
                            "distorted_atoms": [
                                [10, "Cd"],
                                [22, "Cd"],
                                [29, "Cd"],
                                [1, "Cd"],
                            ],
                            "distortion_parameters": {
                                "distortion_increment": 0.25,
                                "bond_distortions": [
                                    -0.5,
                                    -0.25,
                                    0.0,
                                    0.25,
                                    0.5,
                                ],
                                "local_rattle": False,
                                "mc_rattle_parameters": {"stdev": 0.28333683853583164},
                            },
                        },
                    },
                    "defect_site_index": 0,
                }
            },
        }
        # check defects from old metadata file are in new metadata file
        with open("distortion_metadata.json") as metadata_file:
            metadata = json.load(metadata_file)
        print(metadata, kwarged_Int_Cd_2_dict)  # for debugging
        np.testing.assert_equal(metadata, kwarged_Int_Cd_2_dict)

        self.tearDown()
        test_yml = """
        bond_distortions: [-0.5, -0.25, 0.0, 0.25, 0.5]
        name: Wally_McDoodle
        local_rattle: True
        stdev: 0.25
        seed: 42
        """  # previous default
        with open("test_config.yml", "w+") as fp:
            fp.write(test_yml)

        result, _, _, _ = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-c",
                "0",
                "--config",
                "test_config.yml",
            ],
        )
        assert result.exit_code == 0
        assert "Auto site-matching identified" in result.output  # medium verbosity
        assert "Oxidation states were not explicitly set" in result.output
        assert (
            "Applying ShakeNBreak... Will apply the following bond distortions: ['-0.5', '-0.25', '0.0',"
            " '0.25', '0.5']. Then, will rattle with a std dev of 0.25 Angstrom" in result.output
        )
        assert "Defect: Wally_McDoodle" in result.output
        assert "Number of missing electrons in neutral state: 2" in result.output
        assert (
            "Defect Wally_McDoodle in charge state: 0. Number of distorted neighbours: 2" in result.output
        )
        # check if correct files were created:
        V_Cd_Bond_Distortion_folder = "Wally_McDoodle_0/Bond_Distortion_-50.0%"
        assert os.path.exists(V_Cd_Bond_Distortion_folder)
        assert os.path.exists("Wally_McDoodle_0/Unperturbed")
        V_Cd_minus0pt5_rattled_POSCAR = Poscar.from_file(V_Cd_Bond_Distortion_folder + "/POSCAR")
        assert V_Cd_minus0pt5_rattled_POSCAR.comment == "-50.0% N(Distort)=2 ~[0.0,0.0,0.0]"  # default
        assert V_Cd_minus0pt5_rattled_POSCAR.structure == self.V_Cd_minus0pt5_struc_local_rattled

        # test min, max charge setting:
        self.tearDown()
        test_yml = """
                min_charge: -7
                max_charge: -5
                """
        with open("test_config.yml", "w+") as fp:
            fp.write(test_yml)

        result, _, _, _ = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "--config",
                "test_config.yml",
            ],
        )
        defect_name = "v_Cd_Td_Te2.83"
        assert result.exit_code == 0
        assert (
            f"Defect {defect_name} in charge state: -7. Number of distorted neighbours: 3" in result.output
        )
        assert (
            f"Defect {defect_name} in charge state: -6. Number of distorted neighbours: 4" in result.output
        )
        assert (
            f"Defect {defect_name} in charge state: -5. Number of distorted neighbours: 3" in result.output
        )
        assert f"Defect {defect_name} in charge state: -4" not in result.output
        assert f"Defect {defect_name} in charge state: 0" not in result.output
        assert os.path.exists(f"{defect_name}_-7")
        assert os.path.exists(f"{defect_name}_-6")
        assert os.path.exists(f"{defect_name}_-5")
        assert os.path.exists(f"{defect_name}_-5/Unperturbed")
        assert os.path.exists(f"{defect_name}_-5/Bond_Distortion_40.0%")
        assert not os.path.exists(f"{defect_name}_-4")

        # test priority (CLI > config)
        self.tearDown()
        test_yml = """
charge: 1
stdev: 0.25
seed: 42
        """  # previous default
        with open("test_config.yml", "w+") as fp:
            fp.write(test_yml)

        result, _, _, _ = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-c",
                "0",
                "--name",
                "vac_1_Cd",
                "--config",
                "test_config.yml",
            ],
        )
        assert result.exit_code == 0
        assert "Defect vac_1_Cd in charge state: 0" in result.output
        assert "Defect vac_1_Cd in charge state: +1" not in result.output
        # test parsed Defect json
        defect = loadfn("SnB_generate_Defect.json")
        vac = generate_defect_object(
            self.cdte_doped_defect_dict["vacancies"][0],
            self.cdte_doped_defect_dict["bulk"],
            charges=[
                0,
            ],  # CLI charge
        )  # Vacancy object
        assert defect.defect_site_index == vac.defect_site_index
        assert defect.user_charges == vac.user_charges
        assert list(defect.defect_site.frac_coords) == list(vac.defect_site.frac_coords)

        # Test non-sense key in config - should be ignored
        # and not feed into Distortions()
        test_yml = """charges: [0,]
defect_coords: [0,0,0]
bond_distortions: [0.3,]
name: vac_1_Cd
local_rattle: False
nonsense_key: nonsense_value"""
        with open("test_config.yml", "w") as fp:
            fp.write(test_yml)

        result, _, _, w = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-c 0",
                "--config",
                "test_config.yml",
                "--name",
                "vac_1_Cd",  # to match saved json
            ],
        )
        assert result.exit_code == 0
        assert "Defect vac_1_Cd in charge state: 0" in result.output
        assert "Defect vac_1_Cd in charge state: -1" not in result.output
        assert w[0].category is UserWarning
        assert (
            str(w[0].message)
            == "Defect charges were specified using the CLI option, but `charges` was also specified in"
            " the `--config` file -- this will be ignored!"
        )
        self.tearDown()

    def test_snb_generate_all_decorated_bulk(self):
        """Test that ``generate_all`` uses the oxidation states of a decorated bulk, like ``generate``."""
        os.mkdir("pesky_defects")
        shutil.copyfile(f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR", "pesky_defects/v_Cd_POSCAR")
        bulk = Structure.from_file(f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR")
        bulk.add_oxidation_state_by_element({"Cd": 1, "Te": -1})
        bulk.to(filename="v_Cd_bulk.json")
        result = self._run_cli(["generate_all", "-d", "pesky_defects/", "-b", "v_Cd_bulk.json"])[0]
        assert result.exit_code == 0
        defect = loadfn("SnB_generate_all_defects_dict.json")["v_Cd_Td_Te2.83"][0].defect
        assert defect.oxi_state == -1  # from Cd+ in the bulk file (-2 if oxidation states are re-guessed)

    def test_snb_generate_all(self):
        """Test generate_all() function."""
        # Test parsing defects from folders with non-standard names and default charge states
        # Also test local rattle parameter
        # Create a folder for defect files / directories
        defects_dir = "pesky_defects"
        os.mkdir(defects_dir)
        defect_name = "v_Cd_Td_Te2.83"
        os.mkdir(f"{defects_dir}/{defect_name}")  # non-standard defect name
        shutil.copyfile(
            f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
            f"{defects_dir}/{defect_name}/POSCAR",
        )
        # CONFIG file
        test_yml = """bond_distortions: [0.3,]
local_rattle: True
stdev: 0.25
seed: 42
POTCAR:
  Cd: Cd_sv_GW"""  # previous default rattle settings
        with open("test_config.yml", "w+") as fp:
            fp.write(test_yml)

        result, _, _, w = self._run_cli(
            [
                "generate_all",
                "-d",
                f"{defects_dir}/",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-v",
                "--config",
                "test_config.yml",
            ],
        )
        # Test outputs
        assert result.exit_code == 0
        assert os.path.exists("SnB_generate_all_defects_dict.json")
        defects_dict = loadfn("SnB_generate_all_defects_dict.json")
        assert defect_name in defects_dict
        assert "Auto site-matching identified" in result.output
        assert "Oxidation states were not explicitly set" in result.output
        assert (
            "Applying ShakeNBreak... Will apply the following bond distortions: ['0.3']. Then, will rattle"
            " with a std dev of 0.25 Angstrom" in result.output
        )
        assert f"Defect: {defect_name}" in result.output
        assert "Number of missing electrons in neutral state: 2" in result.output
        # Charge states
        assert (
            f"Defect {defect_name} in charge state: -2. Number of distorted neighbours: 0" in result.output
        )
        assert (
            f"Defect {defect_name} in charge state: -1. Number of distorted neighbours: 1" in result.output
        )
        assert "--Distortion 30.0%" in result.output
        assert (
            "\tDefect Site Index / Frac Coords: [0. 0. 0.]\n            Original Neighbour Distances:"
            " [(2.83, 32, 'Te')]\n            Distorted Neighbour Distances:\n\t[(3.68, 32, 'Te')]"
            in result.output
        )
        assert (
            f"Defect {defect_name} in charge state: 0. Number of distorted neighbours: 2" in result.output
        )
        assert "--Distortion 30.0%" in result.output
        assert (
            "\tDefect Site Index / Frac Coords: [0. 0. 0.]\n            Original Neighbour Distances:"
            " [(2.83, 32, 'Te'), (2.83, 41, 'Te')]\n            Distorted Neighbour Distances:\n\t[(3.68,"
            " 32, 'Te'), (3.68, 41, 'Te')]" in result.output
        )
        assert (
            f"Defect {defect_name} in charge state: +1. Number of distorted neighbours: 3" in result.output
        )
        assert "--Distortion 30.0%" in result.output
        assert (
            "\tDefect Site Index / Frac Coords: [0. 0. 0.]\n            Original Neighbour Distances:"
            " [(2.83, 32, 'Te'), (2.83, 41, 'Te'), (2.83, 51, 'Te')]\n            Distorted Neighbour"
            " Distances:\n\t[(3.68, 32, 'Te'), (3.68, 41, 'Te'), (3.68, 51, 'Te')]" in result.output
        )
        assert f"Defect {defect_name} in charge state: +2." not in result.output  # old default
        for charge in [1, *list(range(-1, 2))]:
            for dist in ["Unperturbed", "Bond_Distortion_30.0%"]:
                assert os.path.exists(f"{defect_name}_{'+' if charge > 0 else ''}{charge}/{dist}/POSCAR")
        for dist in ["Unperturbed", "Rattled"]:
            # -2 has 0 electron change -> only Unperturbed & rattled folders
            assert os.path.exists(f"{defect_name}_-2/{dist}/POSCAR")
        # check POSCAR
        assert (
            Structure.from_file(f"{defect_name}_0/Bond_Distortion_30.0%/POSCAR")
            == self.V_Cd_0pt3_local_rattled
        )
        kpoints = Kpoints.from_file(f"{defect_name}_0/Bond_Distortion_30.0%/KPOINTS")
        assert kpoints.kpts == [(1, 1, 1)]

        if _potcars_available():
            v_Cd_INCAR = Incar.from_file(f"{defect_name}_0/Bond_Distortion_30.0%/INCAR")
            assert v_Cd_INCAR == self.V_Cd_INCAR  # NELECT has changed due to POTCARs, but NELECT not
            # set (by default) for neutral defects in doped >=3.1

            # check if POTCARs have been written:
            potcar = Potcar.from_file(f"{defect_name}_0/Bond_Distortion_30.0%/POTCAR")
            assert set(potcar.as_dict()["symbols"]) == {"Cd_sv_GW", "Te"}

        if_present_rm(defects_dir)
        for charge in range(-2, 3):
            if_present_rm(f"{defect_name}_{'+' if charge > 0 else ''}{charge}")
        self.tearDown()

        # Test defects not organised in folders
        # Test defect_settings (charges, defect index/coords)
        os.mkdir(defects_dir)
        shutil.copyfile(
            f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
            f"{defects_dir}/{defect_name}_POSCAR",
        )
        # CONFIG file
        test_yml = f"""
        defects:
            {defect_name}:
                charges: [0,]
                defect_coords: [0.0, 0.0, 0.0]
        bond_distortions: [0.3,]
        local_rattle: True
        stdev: 0.25
        seed: 42
        """  # previous default
        with open("test_config.yml", "w") as fp:
            fp.write(test_yml)
        result, _, _, w = self._run_cli(
            [
                "generate_all",
                "-d",
                f"{defects_dir}/",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-v",
                "--config",
                "test_config.yml",
            ],
        )
        # Test outputs
        assert result.exit_code == 0
        assert "Auto site-matching identified" in result.output
        assert "Oxidation states were not explicitly set" in result.output
        # self.assertFalse(w) # no warnings (charges set in config file)
        # Only neutral charge state
        assert (
            f"Defect {defect_name} in charge state: -1. Number of distorted neighbours: 1"
            not in result.output
        )
        assert (
            f"Defect {defect_name} in charge state: 0. Number of distorted neighbours: 2" in result.output
        )
        assert "--Distortion 30.0%" in result.output
        assert (
            "\tDefect Site Index / Frac Coords: [0. 0. 0.]\n            Original Neighbour Distances:"
            " [(2.83, 32, 'Te'), (2.83, 41, 'Te')]\n            Distorted Neighbour Distances:\n\t[(3.68,"
            " 32, 'Te'), (3.68, 41, 'Te')]" in result.output
        )
        for dist in ["Unperturbed", "Bond_Distortion_30.0%"]:
            assert os.path.exists(f"{defect_name}_0/{dist}/POSCAR")
        assert not os.path.exists(f"{defect_name}_-1/Unperturbed/POSCAR")
        # check POSCAR
        assert (
            Structure.from_file(f"{defect_name}_0/Bond_Distortion_30.0%/POSCAR")
            == self.V_Cd_0pt3_local_rattled
        )
        if_present_rm(f"{defect_name}_0")
        self.tearDown()

        # Test defects with new pymatgen naming
        # Test defect_settings (charges, defect index/coords)
        os.mkdir(defects_dir)
        os.mkdir(f"{defects_dir}/{defect_name}")
        shutil.copyfile(
            f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
            f"{defects_dir}/{defect_name}/POSCAR",
        )
        # CONFIG file
        test_yml = f"""
                defects:
                    {defect_name}:
                        charges: [0,]
                        defect_coords: [0.0, 0.0, 0.0]
                bond_distortions: [0.3,]
                local_rattle: True
                stdev: 0.25
                seed: 42
                """  # previous default
        with open("test_config.yml", "w") as fp:
            fp.write(test_yml)
        result, _, _, w = self._run_cli(
            [
                "generate_all",
                "-d",
                f"{defects_dir}/",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-v",
                "--config",
                "test_config.yml",
            ],
        )
        # Test outputs
        assert result.exit_code == 0
        assert "Auto site-matching identified" in result.output
        assert "Oxidation states were not explicitly set" in result.output
        # self.assertFalse(w) # no warnings (charges set in config file)
        # Only neutral charge state
        assert (
            f"Defect {defect_name} in charge state: -1. Number of distorted neighbours: 1"
            not in result.output
        )
        assert (
            f"Defect {defect_name} in charge state: 0. Number of distorted neighbours: 2" in result.output
        )
        assert "--Distortion 30.0%" in result.output
        assert (
            "\tDefect Site Index / Frac Coords: [0. 0. 0.]\n            Original Neighbour Distances:"
            " [(2.83, 32, 'Te'), (2.83, 41, 'Te')]\n            Distorted Neighbour Distances:\n\t[(3.68,"
            " 32, 'Te'), (3.68, 41, 'Te')]" in result.output
        )
        for dist in ["Unperturbed", "Bond_Distortion_30.0%"]:
            assert os.path.exists(f"{defect_name}_0/{dist}/POSCAR")
        assert not os.path.exists(f"{defect_name}_-1/Unperturbed/POSCAR")
        # check POSCAR
        assert (
            Structure.from_file(f"{defect_name}_0/Bond_Distortion_30.0%/POSCAR")
            == self.V_Cd_0pt3_local_rattled
        )
        if_present_rm(f"{defect_name}_0")
        self.tearDown()

        # Test wrong names in config file (different from defect folders)
        # Names of defect folders/files should be used as defect names
        # CONFIG file
        # Create a folder for defect files / directories
        defects_dir = "pesky_defects"
        os.mkdir(defects_dir)
        os.mkdir(f"{defects_dir}/{defect_name}")  # non-standard defect name
        shutil.copyfile(
            f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
            f"{defects_dir}/{defect_name}/POSCAR",
        )
        wrong_defect_name = "Wally_McDoodle"
        test_yml = f"""
        defects:
            {wrong_defect_name}:
                charges: [0,]
                defect_coords: [0.0, 0.0, 0.0]
        bond_distortions: [0.3,]
        """
        with open("test_config.yml", "w") as fp:
            fp.write(test_yml)
        result, _, _, w = self._run_cli(
            [
                "generate_all",
                "-d",
                f"{defects_dir}/",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-v",
                "--config",
                "test_config.yml",
            ],
        )
        # Test outputs
        assert result.exit_code == 0
        assert "Auto site-matching identified" in result.output
        assert "Oxidation states were not explicitly set" in result.output
        assert w[0].category is UserWarning
        assert (
            f"Defect {defect_name} not found in config file test_config.yml. Will parse defect name from"
            " folders/files." == str(w[0].message)
        )  # Defect name not parsed from config
        assert (
            "Applying ShakeNBreak... Will apply the following bond distortions: ['0.3']. Then, "
            "will rattle with a std dev of 0.28 Angstrom"
            in result.output  # test auto-determined stdev and bond length
        )
        # Only neutral charge state
        assert (
            f"Defect {defect_name} in charge state: 0. Number of distorted neighbours: 2" in result.output
        )
        assert "--Distortion 30.0%" in result.output
        assert (
            "\tDefect Site Index / Frac Coords: [0. 0. 0.]\n            Original Neighbour Distances:"
            " [(2.83, 32, 'Te'), (2.83, 41, 'Te')]\n            Distorted Neighbour Distances:\n\t[(3.68,"
            " 32, 'Te'), (3.68, 41, 'Te')]" in result.output
        )
        for dist in ["Unperturbed", "Bond_Distortion_30.0%"]:
            assert os.path.exists(f"{defect_name}_0/{dist}/POSCAR")
        self.tearDown()

        # Test wrong folder defect name -> named according to defect object
        defects_dir = "pesky_defects"
        defect_name = "Wally_McDoodle"
        os.mkdir(defects_dir)
        os.mkdir(f"{defects_dir}/{defect_name}")  # non-standard defect name
        shutil.copyfile(
            f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
            f"{defects_dir}/{defect_name}/POSCAR",
        )
        test_yml = """
        defects:
            V_Cd:
                charges: [0,]
                defect_coords: [0.0, 0.0, 0.0]
        bond_distortions: [0.3,]
        """
        with open("test_config.yml", "w") as fp:
            fp.write(test_yml)
        result, _, _, w = self._run_cli(
            [
                "generate_all",
                "-d",
                f"{defects_dir}/",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-v",
                "--config",
                "test_config.yml",
            ],
        )
        # Test outputs
        assert result.exit_code == 0
        assert "Auto site-matching identified" in result.output
        assert "Oxidation states were not explicitly set" in result.output
        assert w[0].category is UserWarning
        assert (
            f"Defect {defect_name} not found in config file test_config.yml. Will parse defect name from"
            " folders/files." == str(w[0].message)
        )  # Defect name not parsed from config
        assert (
            "Applying ShakeNBreak... Will apply the following bond distortions: ['0.3']. Then, "
            "will rattle with a std dev of 0.28 Angstrom"
            in result.output  # test auto-determined stdev and bond length
        )
        assert (
            "Defect v_Cd_Td_Te2.83 in charge state: 0. Number of distorted neighbours: 2" in result.output
        )
        # Not only neutral charge state because auto-determined defect name doesn't match config
        assert (
            "Defect v_Cd_Td_Te2.83 in charge state: -2. Number of distorted neighbours: 0" in result.output
        )
        assert "--Distortion 30.0%" in result.output
        assert (
            "\tDefect Site Index / Frac Coords: [0. 0. 0.]\n            Original Neighbour Distances:"
            " [(2.83, 32, 'Te'), (2.83, 41, 'Te')]\n            Distorted Neighbour Distances:\n\t[(3.68,"
            " 32, 'Te'), (3.68, 41, 'Te')]" in result.output
        )
        for dist in ["Unperturbed", "Bond_Distortion_30.0%"]:
            assert os.path.exists(f"v_Cd_Td_Te2.83_0/{dist}/POSCAR")
            assert os.path.exists(f"v_Cd_Td_Te2.83_-1/{dist}/POSCAR")
        # The input_file option is tested in local test, as INCAR
        # not written in Github Actions

        # test padding
        defect_name = "v_Cd_Td_Te2.83"
        os.mkdir(f"{defects_dir}/{defect_name}")  # non-standard defect name
        shutil.copyfile(
            f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
            f"{defects_dir}/{defect_name}_POSCAR",
        )
        result, _, _, _ = self._run_cli(
            [
                "generate_all",
                "-d",
                f"{defects_dir}/",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-p",
                "4",
            ],
        )
        print(result.output)
        # check print info message:
        assert (
            "Defect charge states will be set to the range: 0 - {Defect oxidation state}, with a `padding"
            " = 4` on either side of this range." in result.output
        )

        assert (
            f"Defect {defect_name} in charge state: -6. Number of distorted neighbours: 4" in result.output
        )
        assert f"Defect {defect_name} in charge state: -7." not in result.output
        assert f"Defect {defect_name} in charge state: +5." not in result.output

        # check if correct files were created:
        assert os.path.exists(f"{defect_name}_-6")
        assert not os.path.exists(f"{defect_name}_+5")
        assert not os.path.exists(f"{defect_name}_-7")

    def test_example_generate_all_config(self):
        """Test that ``generate_all`` runs with the example config as is, with matching defect names."""
        os.mkdir("pesky_defects")
        for name, poscar in [("vac_1_Cd", "CdTe_V_Cd_POSCAR"), ("Int_Cd_2", "CdTe_Int_Cd_2_POSCAR")]:
            shutil.copyfile(f"{self.VASP_CDTE_DATA_DIR}/{poscar}", f"pesky_defects/{name}_POSCAR")
        os.chdir("pesky_defects")  # ``--defects`` defaults to the current directory
        bulk = f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR"
        config = os.path.join(
            os.path.dirname(file_path), "shakenbreak/SnB_input_files/example_generate_all_config.yaml"
        )
        result, _, _, w = self._run_cli(["generate_all", "-b", bulk, "--config", config])
        assert result.exit_code == 0
        for message in [
            "not found in config file",
            "do not match any of the input defects",
            "predicted a different defect site",  # also given for negative ``defect_index`` previously
        ]:
            assert not any(message in str(warning.message) for warning in w)
        settings, defects_dict = loadfn(config), loadfn("SnB_generate_all_defects_dict.json")
        for setting in ["distorted_elements", "dict_number_electrons_user"]:
            assert settings[setting].keys() <= defects_dict.keys()  # otherwise ignored
        # count from config for the interstitial (correct sign), and automatic count for the vacancy:
        assert "Number of extra electrons in neutral state: 2" in result.output
        assert "Number of missing electrons in neutral state: 2" in result.output
        assert os.path.exists("v_Cd_Td_Te2.83_0/Dimer")  # default for vacancies

    def test_potcar_functional_config(self):
        """
        Test that ``POTCAR_FUNCTIONAL`` in the config file is used, and that the ``snb-generate`` example
        config (with all options commented out) gives the defaults; both previously failed.
        """
        os.mkdir("pesky_defects")
        os.chdir("pesky_defects")  # ``--defects`` defaults to the current directory
        shutil.copyfile(f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR", "v_Cd_POSCAR")
        bulk = f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR"
        with open("test_config.yml", "w") as fp:
            fp.write("POTCAR_FUNCTIONAL: PBE_54\ndefects:  # empty section")
        example = f"{os.path.dirname(file_path)}/shakenbreak/SnB_input_files/example_generate_config.yaml"
        for config, functional in [("test_config.yml", "PBE_54"), (example, "PBE")]:
            for command in [["generate", "-d", "v_Cd_POSCAR"], ["generate_all"]]:
                with patch("shakenbreak.input.Distortions.write_vasp_files") as write_vasp_files:
                    self._run_cli([*command, "-b", bulk, "--config", config])
                assert write_vasp_files.call_args.kwargs["user_potcar_functional"] == functional

    def test_snb_generate_all_defect_position_without_charges(self):
        """
        Test ``generate_all`` with ``defect_index`` (including 0, previously ignored) or ``defect_coords``
        set for a defect in the config file, without ``charges`` (previously crashed) or with
        ``charge: 0``.
        """
        v_cd = self.CdTe_bulk_struc.copy()
        v_cd.remove_sites([5])  # auto site-matching gives site 5, so site 0 must come from the config
        for position, charge, site in [
            ("defect_index: 0", "", "[0.000, 0.000, 0.000]"),
            ("defect_coords: [0.5, 0.0, 0.5]", "", "[0.500, 0.000, 0.500]"),
            ("defect_index: 0", "charge: 0", "[0.000, 0.000, 0.000]"),
        ]:
            os.mkdir("pesky_defects")
            v_cd.to(filename="pesky_defects/v_Cd_POSCAR", fmt="poscar")
            with open("test_config.yml", "w") as fp:
                fp.write(
                    f"defects:\n  v_Cd:\n    {position}\n    {charge}\nbond_distortions: [0.3,]\n"
                    "dict_number_electrons_user: {v_Cd_Td_Te2.83: 3}\n"  # 2 if determined automatically
                )
            result = self._run_cli(
                [
                    "generate_all",
                    "-d",
                    "pesky_defects/",
                    "-b",
                    f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                    "--config",
                    "test_config.yml",
                ],
            )[0]
            assert result.exit_code == 0
            assert f"with site Cd at {site}" in result.output  # user-specified site used
            assert "Number of missing electrons in neutral state: 3" in result.output
            charge_states = [0] if charge else range(-3, 2)  # default charge states if not set
            assert sorted(i for i in os.listdir() if i.startswith("v_Cd_Td_Te2.83_")) == sorted(
                f"v_Cd_Td_Te2.83_{'+' if q > 0 else ''}{q}" for q in charge_states
            )
            self.tearDown()

    @unittest.skipIf(os.name == "nt", "snb-run requires bash")
    def test_run(self):
        """Test snb-run function."""
        os.chdir(self.VASP_TIO2_DATA_DIR)
        self.copy_v_Ti_OUTCARs()
        proc = subprocess.Popen(["snb-run", "-v"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out = str(proc.communicate()[0])
        assert (
            "Job file 'job' not found, so will only save files and submit jobs in folders with 'job'"
            " present" in out
        )
        assert "Bond_Distortion_-40.0% fully relaxed" in out
        assert "Unperturbed fully relaxed" in out
        assert "Bond_Distortion_10.0% fully relaxed" not in out  # also present
        # but no OUTCAR so shouldn't print message

        # test job submit command
        with open("job_file", "w") as fp:
            fp.write("Test pop")
        proc = subprocess.Popen(
            ["snb-run", "-v", "-s echo", "-n this", "-j job_file"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # setting 'job command' to 'echo' to
        out = str(proc.communicate()[0])
        assert (
            "Job file 'job_file' not found, so will only save files and submit jobs in folders with"
            " 'job_file' present" not in out
        )
        assert "Bond_Distortion_-40.0% fully relaxed" in out
        assert "Unperturbed fully relaxed" in out
        assert "Bond_Distortion_10.0% fully relaxed" not in out  # also present but no OUTCAR
        assert "Running job for Bond_Distortion_10.0%" in out
        assert "this vac_1_Ti_0_10.0% job_file" in out  # job submit command
        assert os.path.exists("Bond_Distortion_10.0%/job_file")

        if_present_rm("job_file")
        if_present_rm("Bond_Distortion_10.0%/job_file")

        # test job file in different directory
        with open("../job_file", "w") as fp:
            fp.write("Test pop")
        proc = subprocess.Popen(
            ["snb-run", "-v", "-s echo", "-n this", "-j ../job_file"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # setting 'job command' to 'echo' to
        out = str(proc.communicate()[0])
        assert (
            "Job file '../job_file' not found, so will only save files and submit jobs in folders with"
            " 'job_file' present" not in out
        )
        assert "Bond_Distortion_-40.0% fully relaxed" in out
        assert "Unperturbed fully relaxed" in out
        assert "Bond_Distortion_10.0% fully relaxed" not in out  # also present but no OUTCAR
        assert "Running job for Bond_Distortion_10.0%" in out
        assert "this vac_1_Ti_0_10.0% job_file" in out  # job submit command
        assert os.path.exists("Bond_Distortion_10.0%/job_file")

        if_present_rm("../job_file")
        if_present_rm("Bond_Distortion_10.0%/job_file")

        # test save_vasp_files:
        car_files = [
            file for file in os.listdir("Bond_Distortion_10.0%") if "CAR_" in file and "on" in file
        ]
        for file in car_files:  # remove
            os.remove(f"Bond_Distortion_10.0%/{file}")

        with open("Bond_Distortion_10.0%/OUTCAR", "w") as fp:
            fp.write("Test pop")
        proc = subprocess.Popen(["snb-run", "-v"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out = str(proc.communicate()[0])
        assert "Bond_Distortion_10.0% not (fully) relaxed, saving files and rerunning" in out
        saved_files = [
            file for file in os.listdir("Bond_Distortion_10.0%") if "on" in file and "CAR_" in file
        ]  # contcar and outcar
        assert len(saved_files) == 0  # no saved files, because submit command will fail

        # with job file present, but failing job submit command (no file saving)
        with open("job", "w") as fp:
            fp.write("Test pop")
        proc = subprocess.Popen(["snb-run", "-v"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out = str(proc.communicate()[0])
        assert "Bond_Distortion_10.0% not (fully) relaxed, saving files and rerunning" in out
        saved_files = [
            file for file in os.listdir("Bond_Distortion_10.0%") if "on" in file and "CAR_" in file
        ]
        assert len(saved_files) == 0  # no saved files, because submit command fails

        # with working (fake) job submit command:
        proc = subprocess.Popen(
            ["snb-run", "-s echo", "-n this"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        out = str(proc.communicate()[0])
        assert "Bond_Distortion_10.0% not (fully) relaxed, saving files and rerunning" in out
        saved_files = [
            file for file in os.listdir("Bond_Distortion_10.0%") if "on" in file and "CAR_" in file
        ]  # poscar, contcar and outcar
        assert len(saved_files) == 3  # POSCAR, CONTCAR, OUTCAR
        assert len([i for i in saved_files if "POSCAR" in i]) == 1
        assert len([i for i in saved_files if "CONTCAR" in i]) == 1
        assert len([i for i in saved_files if "OUTCAR" in i]) == 1
        for i in saved_files:
            os.remove(f"Bond_Distortion_10.0%/{i}")
        os.remove("Bond_Distortion_10.0%/OUTCAR")
        os.remove("Bond_Distortion_10.0%/POSCAR")
        if_present_rm("Bond_Distortion_10.0%/job")
        if_present_rm("job")

        # test "all" behaviour
        os.chdir("..")
        shutil.copytree("vac_1_Ti_0", "vac_1_Ti_1")
        shutil.copyfile(
            "v_Ge_s16_0/Bond_Distortion_-60.0%/OUTCAR",
            "v_Ge_s16_0/Bond_Distortion_-60.0%/prev_otcr",
        )
        proc = subprocess.Popen(["snb-run", "-v"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out = str(proc.communicate()[0])
        assert "Looping through distortion folders for v_Ca_s0_0" in out
        assert "No distortion folders found in current directory" in out  # no dist folders for this defect
        assert "Looping through distortion folders for vac_1_Ti_0" in out
        assert "Looping through distortion folders for vac_1_Ti_1" in out
        assert "Looping through distortion folders for v_Ge_s16_0" in out
        # Check it filters distortions stuck in high energy basins for v_Ge (50%, while -60% is handled
        #  separately as the energy doesn't change for the last 50 steps)
        assert "More than 150 ionic steps present for Bond_Distortion_50.0%." in out
        assert "Bond_Distortion_40.0% not (fully) relaxed, saving files and rerunning" in out
        assert not os.path.exists("v_Ge_s16_0/Bond_Distortion_-60.0%_High_Energy")
        assert os.path.exists("v_Ge_s16_0/Bond_Distortion_50.0%_High_Energy")
        assert not os.path.exists("v_Ge_s16_0/Bond_Distortion_50.0%")
        # Check number of OUTCARs in Bond_Distortion_50.0%_High_Energy
        outcars = [f for f in os.listdir("v_Ge_s16_0/Bond_Distortion_50.0%_High_Energy") if "OUTCAR" in f]
        assert len(outcars) == 6  # last OUTCAR not saved cause high energy distortion
        outcars = [f for f in os.listdir("v_Ge_s16_0/Bond_Distortion_40.0%") if "OUTCAR" in f]
        assert len(outcars) == 3  # last OUTCAR saved
        # Clean up; rename high energy directories
        os.rename(
            "v_Ge_s16_0/Bond_Distortion_50.0%_High_Energy",
            "v_Ge_s16_0/Bond_Distortion_50.0%",
        )
        # Remove saved OUTCAR in Bond_Distortion_40.0%
        for f in os.listdir("v_Ge_s16_0/Bond_Distortion_40.0%"):
            if f not in [
                "OUTCAR",
                "OUTCAR_08_01_43on29_03_23",
                "OUTCAR_15_27_15on28_03_23",
            ]:
                os.remove(f"v_Ge_s16_0/Bond_Distortion_40.0%/{f}")
        shutil.rmtree("vac_1_Ti_1")
        shutil.move(
            "v_Ge_s16_0/Bond_Distortion_-60.0%/prev_otcr",
            "v_Ge_s16_0/Bond_Distortion_-60.0%/OUTCAR",
        )

        os.chdir("..")
        proc = subprocess.Popen(["snb-run", "-v"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out = str(proc.communicate()[0])
        assert (
            "No defect folders (with names ending in a number (charge state)) found in current directory"
            in out
        )

        # test ignoring and renaming when positive energies present in OUTCAR
        os.chdir(self.VASP_TIO2_DATA_DIR)
        with open("job_file", "w") as fp:
            fp.write("Test pop")
        positive_energies_outcar_string = """
energy  without entropy=     1156.08478433  energy(sigma->0) =     1156.08478433
energy  without entropy=     2923.36313118  energy(sigma->0) =     2923.36252910
energy  without entropy=     3785.53283598  energy(sigma->0) =     3785.53033686
energy  without entropy=     2944.54877982  energy(sigma->0) =     2944.54877982
energy  without entropy=     5882.47593917  energy(sigma->0) =     5882.47494166
energy  without entropy=      762.73605542  energy(sigma->0) =      762.73605542
energy  without entropy=      675.21988502  energy(sigma->0) =      675.21988502
energy  without entropy=      661.30956300  energy(sigma->0) =      661.30956300
energy  without entropy=        9.90115363  energy(sigma->0) =        9.90115363
energy  without entropy=        9.11186084  energy(sigma->0) =        9.11186084
energy  without entropy=        7.99185422  energy(sigma->0) =        7.99185422
"""
        with open("Bond_Distortion_10.0%/OUTCAR", "w") as fp:
            fp.write(positive_energies_outcar_string)
        proc = subprocess.Popen(
            ["snb-run", "-v", "-s echo", "-n this", "-j job_file"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # setting 'job command' to 'echo' to
        out = str(proc.communicate()[0])
        assert "Bond_Distortion_-40.0% fully relaxed" in out
        assert "Unperturbed fully relaxed" in out
        assert "Bond_Distortion_10.0% fully relaxed" not in out  # also present
        assert "Running job for Bond_Distortion_10.0%" not in out
        assert "this vac_1_Ti_0_10.0% job_file" not in out  # job submit command
        assert (
            "Positive energies or forces error encountered for Bond_Distortion_10.0%, ignoring and"
            " renaming to Bond_Distortion_10.0%_High_Energy" in out
        )
        assert not os.path.exists("Bond_Distortion_10.0%")
        assert os.path.exists("Bond_Distortion_10.0%_High_Energy")
        if_present_rm("Bond_Distortion_10.0%_High_Energy/job_file")
        if_present_rm("Bond_Distortion_10.0%_High_Energy/OUTCAR")

        # run again to test ignoring *High_Energy* folder(s)
        proc = subprocess.Popen(
            ["snb-run", "-v", "-s echo", "-n this", "-j job_file"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # setting 'job command' to 'echo' to
        out = str(proc.communicate()[0])
        assert "Bond_Distortion_-40.0% fully relaxed" in out
        assert "Unperturbed fully relaxed" in out
        assert "Bond_Distortion_10.0% fully relaxed" not in out  # also present
        assert "Running job for Bond_Distortion_10.0%" not in out
        assert "this vac_1_Ti_0_10.0% job_file" not in out  # job submit command
        assert (
            "Positive energies or forces encountered for Bond_Distortion_10.0%, ignoring and renaming to"
            " Bond_Distortion_10.0%_High_Energy" not in out
        )
        assert "High_Energy" not in out
        assert not os.path.exists("Bond_Distortion_10.0%")
        assert os.path.exists("Bond_Distortion_10.0%_High_Energy")
        # don't need to remove any files as Bond_Distortion_10.0%_High_Energy has been ignored
        os.rename("Bond_Distortion_10.0%_High_Energy", "Bond_Distortion_10.0%")

        # test runs fine when only positive energies for first 3 ionic steps
        positive_energies_outcar_string = """
        energy  without entropy=     1156.08478433  energy(sigma->0) =     1156.08478433
        energy  without entropy=     2923.36313118  energy(sigma->0) =     2923.36252910
        energy  without entropy=     3785.53283598  energy(sigma->0) =     3785.53033686
        energy  without entropy=     2944.54877982  energy(sigma->0) =     -2944.54877982
        energy  without entropy=     5882.47593917  energy(sigma->0) =     -5882.47494166
        energy  without entropy=      762.73605542  energy(sigma->0) =      -762.73605542
        energy  without entropy=      675.21988502  energy(sigma->0) =      -675.21988502
        """
        with open("Bond_Distortion_10.0%/OUTCAR", "w") as fp:
            fp.write(positive_energies_outcar_string)
        car_files = [
            file for file in os.listdir("Bond_Distortion_10.0%") if "on" in file and "CAR_" in file
        ]
        for i in car_files:  # remove
            os.remove(f"Bond_Distortion_10.0%/{i}")
        proc = subprocess.Popen(
            ["snb-run", "-v", "-s echo", "-n this", "-j job_file"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # setting 'job command' to 'echo' to
        out = str(proc.communicate()[0])
        assert "Bond_Distortion_-40.0% fully relaxed" in out
        assert "Unperturbed fully relaxed" in out
        assert "Bond_Distortion_10.0% fully relaxed" not in out  # also present
        assert "Running job for Bond_Distortion_10.0%" in out
        assert "this vac_1_Ti_0_10.0% job_file" in out  # job submit command
        assert (
            "Positive energies or forces error encountered for Bond_Distortion_10.0%, ignoring and"
            " renaming to Bond_Distortion_10.0%_High_Energy" not in out
        )
        assert not os.path.exists("Bond_Distortion_10.0%_High_Energy")
        assert os.path.exists("Bond_Distortion_10.0%")
        assert "Bond_Distortion_10.0% not (fully) relaxed, saving files and rerunning" in out
        saved_files = [
            file for file in os.listdir("Bond_Distortion_10.0%") if "on" in file and "CAR_" in file
        ]
        assert len(saved_files) == 2  # CONTCAR, OUTCAR
        assert len([i for i in saved_files if "CONTCAR" in i]) == 1
        assert len([i for i in saved_files if "OUTCAR" in i]) == 1
        for i in saved_files:
            os.remove(f"Bond_Distortion_10.0%/{i}")
        os.remove("Bond_Distortion_10.0%/OUTCAR")
        os.remove("Bond_Distortion_10.0%/POSCAR")
        if_present_rm("Bond_Distortion_10.0%/job_file")

        # test ignoring and renaming when forces error in OUTCAR
        def _test_OUTCAR_error(error_string):
            negative_energies_w_error_outcar_string = f"""
energy  without entropy=     -1156.08478433  energy(sigma->0) =     -1156.08478433
energy  without entropy=     -2923.36313118  energy(sigma->0) =     -2923.36252910
energy  without entropy=     -3785.53283598  energy(sigma->0) =     -3785.53033686
energy  without entropy=     -2944.54877982  energy(sigma->0) =     -2944.54877982
energy  without entropy=     -5882.47593917  energy(sigma->0) =     -5882.47494166
energy  without entropy=      -762.73605542  energy(sigma->0) =     -762.73605542
Chosen VASP error message: {error_string}
"""
            with open("Bond_Distortion_10.0%/OUTCAR", "w") as fp:
                fp.write(negative_energies_w_error_outcar_string)
            proc = subprocess.Popen(
                ["snb-run", "-v", "-s echo", "-n this", "-j job_file"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )  # setting 'job command' to 'echo' to
            out = str(proc.communicate()[0])
            assert "Bond_Distortion_-40.0% fully relaxed" in out
            assert "Unperturbed fully relaxed" in out
            assert "Bond_Distortion_10.0% fully relaxed" not in out  # also present
            assert "Running job for Bond_Distortion_10.0%" not in out
            assert "this vac_1_Ti_0_10.0% job_file" not in out  # job submit command
            assert (
                "Positive energies or forces error encountered for Bond_Distortion_10.0%, ignoring and"
                " renaming to Bond_Distortion_10.0%_High_Energy" in out
            )
            assert not os.path.exists("Bond_Distortion_10.0%")
            assert os.path.exists("Bond_Distortion_10.0%_High_Energy")
            if_present_rm("job_file")
            if_present_rm("Bond_Distortion_10.0%_High_Energy/job_file")
            if_present_rm("Bond_Distortion_10.0%_High_Energy/OUTCAR")
            os.rename("Bond_Distortion_10.0%_High_Energy", "Bond_Distortion_10.0%")

        for error in [
            "EDDDAV",
            "ZHEGV",
            "CNORMN",
            "ZPOTRF",
            "ZTRTRI",
            "FEXCP",
            "FEXCF",
        ]:
            _test_OUTCAR_error(error)

        # test treating-as-converged when energy change less than 2 meV and >50 ionic steps
        residual_forces_outcar_string = """
            energy  without entropy=      675.21988502  energy(sigma->0) =      -675.21988502
            """ * 70
        with open("Bond_Distortion_10.0%/OUTCAR", "w") as fp:
            fp.write(residual_forces_outcar_string)
        proc = subprocess.Popen(
            ["snb-run", "-v", "-s echo", "-n this", "-j job_file"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # setting 'job command' to 'echo' to
        out = str(proc.communicate()[0])
        assert "Bond_Distortion_-40.0% fully relaxed" in out
        assert "Unperturbed fully relaxed" in out
        assert "Bond_Distortion_10.0% fully relaxed" not in out
        assert "Running job for Bond_Distortion_10.0%" not in out  # not running job though!
        assert "this vac_1_Ti_0_10.0% job_file" not in out  # job submit command
        assert (
            "Positive energies or forces error encountered for Bond_Distortion_10.0%, ignoring and"
            " renaming to Bond_Distortion_10.0%_High_Energy" not in out
        )
        assert (
            "Bond_Distortion_10.0% has some (small) residual forces but energy converged to < 2 meV,"
            " considering this converged." in out
        )
        assert not os.path.exists("Bond_Distortion_10.0%_High_Energy")
        assert os.path.exists("Bond_Distortion_10.0%")
        assert "Bond_Distortion_10.0% not (fully) relaxed, saving files and rerunning" not in out
        files = os.listdir("Bond_Distortion_10.0%")
        saved_files = [file for file in files if "on" in file and "CAR_" in file]
        assert len(saved_files) == 0

        # Test no rerun when energy initially drops, but then flatlines (considered converged)
        flatlining_outcar_string = (
            """
        energy  without entropy=     -675.21988502  energy(sigma->0) =      -675.21988502
        energy  without entropy=     -676.21988502  energy(sigma->0) =      -676.21988502
        energy  without entropy=     -677.21988502  energy(sigma->0) =      -677.21988502
        energy  without entropy=     -678.21988502  energy(sigma->0) =      -678.21988502
        energy  without entropy=     -679.21988502  energy(sigma->0) =      -679.21988502
        energy  without entropy=     -680.21988502  energy(sigma->0) =      -680.21988502
        """
            + """
        energy  without entropy=     -680.21988502  energy(sigma->0) =      -680.21988502
        """ * 70
        )
        with open("Bond_Distortion_10.0%/OUTCAR", "w") as fp:
            fp.write(flatlining_outcar_string)
        proc = subprocess.Popen(
            ["snb-run", "-v", "-s echo", "-n this", "-j job_file"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # setting 'job command' to 'echo' to
        out = str(proc.communicate()[0])
        assert "Bond_Distortion_-40.0% fully relaxed" in out
        assert "Unperturbed fully relaxed" in out
        assert "Bond_Distortion_10.0% fully relaxed" not in out
        assert "Running job for Bond_Distortion_10.0%" not in out  # not running job though!
        assert "this vac_1_Ti_0_10.0% job_file" not in out  # job submit command
        assert (
            "Positive energies or forces error encountered for Bond_Distortion_10.0%, ignoring and"
            " renaming to Bond_Distortion_10.0%_High_Energy" not in out
        )
        assert (
            "Bond_Distortion_10.0% has some (small) residual forces but energy converged to < 2 meV,"
            " considering this converged." in out
        )
        assert not os.path.exists("Bond_Distortion_10.0%_High_Energy")
        assert os.path.exists("Bond_Distortion_10.0%")
        assert "Bond_Distortion_10.0% not (fully) relaxed, saving files and rerunning" not in out
        files = os.listdir("Bond_Distortion_10.0%")
        saved_files = [file for file in files if "on" in file and "CAR_" in file]
        assert len(saved_files) == 0

        with open("Bond_Distortion_10.0%/OUTCAR", "rb") as fp:
            last_line = str(fp.readlines()[-1])
        assert (
            "ShakeNBreak: <2 meV over last 50 ionic steps for this defect, considering this converged."
            in last_line
        )

        # Test no warning when not verbose
        with open("Bond_Distortion_10.0%/OUTCAR", "w") as fp:
            fp.write(flatlining_outcar_string)
        proc = subprocess.Popen(
            ["snb-run", "-s echo", "-n this", "-j job_file"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # setting 'job command' to 'echo' to
        out = str(proc.communicate()[0])
        assert (
            "Bond_Distortion_10.0% has some (small) residual forces but energy converged to < 2 meV,"
            " considering this converged." not in out
        )

        # Test no warning when already considered converged (warns first time only)
        proc = subprocess.Popen(
            ["snb-run", "-s echo", "-n this", "-j job_file", "-v"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # setting 'job command' to 'echo' to
        out = str(proc.communicate()[0])
        assert (
            "Bond_Distortion_10.0% has some (small) residual forces but energy converged to < 2 meV,"
            " considering this converged." not in out
        )
        os.remove("Bond_Distortion_10.0%/OUTCAR")
        if_present_rm("Bond_Distortion_10.0%/job_file")
        files = os.listdir("Bond_Distortion_10.0%")
        saved_files = [file for file in files if "on" in file and "CAR_" in file]
        for file in saved_files:
            os.remove(f"Bond_Distortion_10.0%/{file}")

        # test not ignoring and renaming when positive energies present in *Unperturbed* OUTCAR
        os.chdir(self.VASP_TIO2_DATA_DIR)
        with open("job_file", "w") as fp:
            fp.write("Test pop")
        positive_energies_outcar_string = """
        energy  without entropy=     1156.08478433  energy(sigma->0) =     1156.08478433
        energy  without entropy=     2923.36313118  energy(sigma->0) =     2923.36252910
        energy  without entropy=     3785.53283598  energy(sigma->0) =     3785.53033686
        energy  without entropy=     2944.54877982  energy(sigma->0) =     2944.54877982
        energy  without entropy=     5882.47593917  energy(sigma->0) =     5882.47494166
        energy  without entropy=      762.73605542  energy(sigma->0) =      762.73605542
        energy  without entropy=      675.21988502  energy(sigma->0) =      675.21988502
        """
        shutil.move("Unperturbed/OUTCAR", "Unperturbed/OUTCAR_backup")
        with open("Unperturbed/OUTCAR", "w") as fp:
            fp.write(positive_energies_outcar_string)
        proc = subprocess.Popen(
            ["snb-run", "-v", "-s echo", "-n this", "-j job_file"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # setting 'job command' to 'echo' to
        out = str(proc.communicate()[0])
        assert "Bond_Distortion_-40.0% fully relaxed" in out
        assert "Unperturbed fully relaxed" not in out
        assert "Running job for Unperturbed" not in out
        assert "this vac_1_Ti_0_10.0% job_file" in out  # job submit command
        assert "Positive energies or forces error encountered for Unperturbed." in out
        assert (
            "This typically indicates the initial defect structure supplied to ShakeNBreak is highly"
            " unstable, often with bond lengths smaller than the ionic radii." in out
        )
        assert "Please check this defect structure and/or the relaxation output files." in out
        assert os.path.exists("Unperturbed")  # not renamed
        shutil.move("Unperturbed/OUTCAR_backup", "Unperturbed/OUTCAR")
        if_present_rm("Unperturbed/job_file")

        # test warning with multiple single-step OUTCARs, and <=1 ionic step in previous calc
        os.chdir(self.VASP_TIO2_DATA_DIR)
        with open("job_file", "w") as fp:
            fp.write("Test pop")
        shutil.copyfile("Unperturbed/CONTCAR", "Unperturbed/POSCAR")
        single_energy_outcar_string = """
        energy  without entropy=     -1156.08478433  energy(sigma->0) =     -1156.08478433
        """
        shutil.move("Unperturbed/OUTCAR", "Unperturbed/OUTCAR_backup")
        for i in range(3):
            with open(f"Unperturbed/OUTCAR_on_{i}", "w") as fp:
                fp.write(single_energy_outcar_string)
        with open("Unperturbed/OUTCAR", "w") as fp:
            fp.write(single_energy_outcar_string)
        proc = subprocess.Popen(
            ["snb-run", "-v", "-s echo", "-n this", "-j job_file"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # setting 'job command' to 'echo' to
        out = str(proc.communicate()[0])
        assert "Bond_Distortion_-40.0% fully relaxed" in out
        assert "Unperturbed fully relaxed" not in out
        assert (
            "Previous run for Unperturbed did not yield more than one ionic step, and multiple OUTCARs"
            " with <=1 ionic" in out
        )
        assert (
            "steps present, suggesting poor convergence. Recommended to manually check the VASP output"
            " files for this!" in out
        )
        assert "Running job for Unperturbed" in out
        assert "this vac_1_Ti_0_10.0% job_file" in out  # job submit command
        assert "Positive energies or forces error encountered for Unperturbed." not in out
        assert os.path.exists("Unperturbed")  # not renamed
        shutil.move("Unperturbed/OUTCAR_backup", "Unperturbed/OUTCAR")
        if_present_rm("Unperturbed/job_file")
        if_present_rm("Unperturbed/POSCAR")
        for i in os.listdir("Unperturbed"):
            if "OUTCAR_on_" in i:
                os.remove(f"Unperturbed/{i}")

        # test no warning with multiple single-step OUTCARs **but CONTCAR different from POSCAR**
        os.chdir(self.VASP_TIO2_DATA_DIR)
        with open("job_file", "w") as fp:
            fp.write("Test pop")
        shutil.copyfile("Bond_Distortion_-40.0%/CONTCAR", "Unperturbed/POSCAR")
        single_energy_outcar_string = """
        energy  without entropy=     -1156.08478433  energy(sigma->0) =     -1156.08478433
        """
        shutil.move("Unperturbed/OUTCAR", "Unperturbed/OUTCAR_backup")
        for i in range(3):
            with open(f"Unperturbed/OUTCAR_on_{i}", "w") as fp:
                fp.write(single_energy_outcar_string)
        with open("Unperturbed/OUTCAR", "w") as fp:
            fp.write(single_energy_outcar_string)
        proc = subprocess.Popen(
            ["snb-run", "-v", "-s echo", "-n this", "-j job_file"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # setting 'job command' to 'echo' to
        out = str(proc.communicate()[0])
        assert "Bond_Distortion_-40.0% fully relaxed" in out
        assert "Unperturbed fully relaxed" not in out
        assert "Previous run for Unperturbed" not in out
        assert "Running job for Unperturbed" in out
        assert "this vac_1_Ti_0_10.0% job_file" in out  # job submit command
        assert "Positive energies or forces error encountered for Unperturbed." not in out
        assert os.path.exists("Unperturbed")  # not renamed
        shutil.move("Unperturbed/OUTCAR_backup", "Unperturbed/OUTCAR")
        if_present_rm("Unperturbed/job_file")
        if_present_rm("Unperturbed/POSCAR")
        for i in os.listdir("Unperturbed"):
            if "on" in i:
                os.remove(f"Unperturbed/{i}")

        # test changing ALGO to All with poor electronic convergence
        poor_electronic_convergence_outcar_string = """
                energy  without entropy=     1156.08478433  energy(sigma->0) =     1156.08478433
                aborting loop EDIFF was not reached
                energy  without entropy=     2923.36313118  energy(sigma->0) =     2923.36252910
                aborting loop EDIFF was not reached
                """
        with open("Bond_Distortion_10.0%/OUTCAR", "w") as fp:
            fp.write(poor_electronic_convergence_outcar_string)
        with open("Bond_Distortion_10.0%/INCAR", "w") as fp:
            fp.write("ALGO = Fast")

        car_files = [
            file for file in os.listdir("Bond_Distortion_10.0%") if "CAR_" in file and "on" in file
        ]
        for file in car_files:
            os.remove(f"Bond_Distortion_10.0%/{file}")

        proc = subprocess.Popen(
            ["snb-run", "-v", "-s echo", "-n this", "-j job_file"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # setting 'job command' to 'echo' to
        out = str(proc.communicate()[0])
        assert "Bond_Distortion_-40.0% fully relaxed" in out
        assert "Unperturbed fully relaxed" in out
        assert "Bond_Distortion_10.0% fully relaxed" not in out  # also present
        assert "Running job for Bond_Distortion_10.0%" in out
        assert "this vac_1_Ti_0_10.0% job_file" in out  # job submit command
        assert not os.path.exists("Bond_Distortion_10.0%_High_Energy")
        assert os.path.exists("Bond_Distortion_10.0%")
        assert "Bond_Distortion_10.0% is showing poor electronic convergence, changing ALGO to All." in out
        assert "Bond_Distortion_10.0% not (fully) relaxed, saving files and rerunning" in out
        with open("Bond_Distortion_10.0%/INCAR") as incar_file:
            assert "ALGO = All" in incar_file.read()
        files = os.listdir("Bond_Distortion_10.0%")
        saved_files = [file for file in files if "on" in file and "CAR_" in file]
        assert len(saved_files) == 3  # INCAR, CONTCAR, OUTCAR
        assert len([i for i in saved_files if "INCAR" in i]) == 1
        assert len([i for i in saved_files if "CONTCAR" in i]) == 1
        assert len([i for i in saved_files if "OUTCAR" in i]) == 1
        for i in saved_files:
            os.remove(f"Bond_Distortion_10.0%/{i}")
        if_present_rm("Bond_Distortion_10.0%/job_file")

        # test changing no message with poor electronic convergence when ALGO already = All
        with open("Bond_Distortion_10.0%/OUTCAR", "w") as fp:
            fp.write(poor_electronic_convergence_outcar_string + "\nIALGO = 58  # i.e. ALGO = All")

        proc = subprocess.Popen(
            ["snb-run", "-v", "-s echo", "-n this", "-j job_file"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # setting 'job command' to 'echo' to
        out = str(proc.communicate()[0])
        assert (
            "Bond_Distortion_10.0% is showing poor electronic convergence, changing ALGO to All."
            not in out
        )
        with open("Bond_Distortion_10.0%/INCAR") as incar_file:
            assert "ALGO = All" in incar_file.read()
        files = os.listdir("Bond_Distortion_10.0%")
        saved_files = [file for file in files if "on" in file and "CAR_" in file]
        for i in saved_files:
            os.remove(f"Bond_Distortion_10.0%/{i}")
        os.remove("Bond_Distortion_10.0%/OUTCAR")
        os.remove("Bond_Distortion_10.0%/POSCAR")
        os.remove("Bond_Distortion_10.0%/INCAR")
        if_present_rm("Bond_Distortion_10.0%/job_file")

        # test changing ISPIN depending on magnetisation from previous runs
        # in VASP TIO2 data directory here, with OUTCARs copied over
        for i in ["Bond_Distortion_-40.0%", "Unperturbed"]:
            with open(f"{i}/INCAR", "w") as fp:
                fp.write("ISPIN = 2")

        shutil.copyfile("Unperturbed/OUTCAR", "Unperturbed/OUTCAR_orig")
        with open("Unperturbed/OUTCAR") as f:
            outcar_string = f.read()
        final_mag_string = outcar_string[-5870:]
        edited_final_mag_string = re.sub(r"[0-9]\.\d+", "0.000", final_mag_string)  # zero magnetisation

        with open("Unperturbed/OUTCAR", "w") as f:
            f.write(outcar_string[:-5870] + edited_final_mag_string)  # zero magnetisation

        proc = subprocess.Popen(
            ["snb-run", "-v", "-s echo", "-n this", "-j job_file"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # setting 'job command' to 'echo' to
        out = str(proc.communicate()[0])
        assert "Bond_Distortion_-40.0% fully relaxed" in out
        assert "Unperturbed fully relaxed" in out
        with open("Bond_Distortion_-40.0%/INCAR") as fp:
            incar_string = fp.read()
        assert "ISPIN = 2" in incar_string  # no change in INCAR as run was fully converged
        assert len(os.listdir("Bond_Distortion_-40.0%")) == 3  # no new files

        with open("Unperturbed/INCAR") as fp:
            incar_string = fp.read()
        assert "ISPIN = 2" in incar_string  # ISPIN not changed in INCAR
        assert len(os.listdir("Unperturbed")) == 4  # no new files (Unperturbed also has OUTCAR_orig)

        # now trick snb-run into thinking calc not converged, so we test the rerun behaviour:
        edited_outcar_string = re.sub(
            "required accuracy",
            "lol nope",
            outcar_string[:-5870] + edited_final_mag_string,
        )
        edited_outcar_string = re.sub("converged", "lol nope", edited_outcar_string)
        with open("Unperturbed/OUTCAR", "w") as f:
            f.write(edited_outcar_string)  # zero magnetisation, unconverged

        proc = subprocess.Popen(
            ["snb-run", "-v", "-s echo", "-n this", "-j job_file"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # setting 'job command' to 'echo'
        out = str(proc.communicate()[0])
        assert "Bond_Distortion_-40.0% fully relaxed" in out
        assert "Unperturbed fully relaxed" not in out
        assert "Running job for Unperturbed" in out
        assert "this vac_1_Ti_0_Unperturbed job_file" in out  # job submit command
        assert "Unperturbed not (fully) relaxed, saving files and rerunning" in out

        with open("Bond_Distortion_-40.0%/INCAR") as fp:
            incar_string = fp.read()
        assert "ISPIN = 2" in incar_string  # no change in INCAR as run was fully converged
        assert len(os.listdir("Bond_Distortion_-40.0%")) == 3  # no new files

        with open("Unperturbed/INCAR") as fp:
            incar_string = fp.read()
        assert (
            "ISPIN = 1  # atomic magnetization in previous run below threshold" in incar_string
        )  # INCAR changed to ISPIN = 1
        assert len(os.listdir("Unperturbed")) == 9  # New files

        files = os.listdir("Unperturbed")
        saved_files = [file for file in files if "on" in file and "CAR_" in file]
        assert len(saved_files) == 3  # INCAR, CONTCAR, OUTCAR
        assert len([i for i in saved_files if "INCAR" in i]) == 1
        old_incar = next(i for i in saved_files if "INCAR" in i)
        with open(f"Unperturbed/{old_incar}") as fp:
            old_incar_string = fp.read()
        assert "ISPIN = 2" in old_incar_string  # Old INCAR unchanged from ISPIN = 2
        assert len([i for i in saved_files if "CONTCAR" in i]) == 1
        assert len([i for i in saved_files if "OUTCAR" in i]) == 1
        for i in saved_files:
            os.remove(f"Unperturbed/{i}")

        # test case of ISPIN = 1 OUTCAR (doesn't crash or anything), with snb-run
        with open("Unperturbed/INCAR", "w") as fp:  # put INCAR back to ISPIN = 2
            fp.write("ISPIN = 2")
        ispin1_outcar_string = re.sub(
            "ISPIN  =      2    spin polarized calculation?",
            "ISPIN  =      1",
            edited_outcar_string,
        )
        with open("Unperturbed/OUTCAR", "w") as f:
            f.write(ispin1_outcar_string)  # zero magnetisation, unconverged, ISPIN = 1

        proc = subprocess.Popen(
            ["snb-run", "-v", "-s echo", "-n this", "-j job_file"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # setting 'job command' to 'echo' to
        out = str(proc.communicate()[0])
        assert "Bond_Distortion_-40.0% fully relaxed" in out
        assert "Unperturbed fully relaxed" not in out
        with open("Bond_Distortion_-40.0%/INCAR") as fp:
            incar_string = fp.read()
        assert "ISPIN = 2" in incar_string  # no change in INCAR as run was fully converged
        assert len(os.listdir("Bond_Distortion_-40.0%")) == 3  # no new files

        with open("Unperturbed/INCAR") as fp:
            incar_string = fp.read()
        assert "ISPIN = 2" in incar_string  # ISPIN not changed in ICNAR
        assert (
            len(os.listdir("Unperturbed")) == 10
        )  # new files as calc being rerun, but without changing ISPIN

    def test_parse(self):
        """
        Test parse() function.
        Implicitly, this also tests the io.parse_energies() function.
        """
        # Specifying defect to parse
        # All OUTCAR's present in distortion directories
        # Energies file already present
        defect = "v_Ti_0"

        def _parse_v_Ti_and_check_output(verbose=False):
            with open(f"{self.EXAMPLE_RESULTS}/{defect}/{defect}.yaml", "w") as f:
                f.write("")  # write empty energies file, otherwise no verbose print because detects
                # that it already exists with the same energies
            args = ["parse", "-d", defect, "-p", self.EXAMPLE_RESULTS]
            if verbose:
                args.append("-v")
            result, _, _, _ = self._run_cli(args, catch_exceptions=True)
            print(f"Output: {result.output}")
            if verbose:
                assert f"Moving old {self.EXAMPLE_RESULTS}/{defect}/{defect}.yaml to " in result.output
            else:
                assert f"Moving old {self.EXAMPLE_RESULTS}/{defect}/{defect}.yaml to " not in result.output
            energies = loadfn(f"{self.EXAMPLE_RESULTS}/{defect}/{defect}.yaml")
            test_energies = {
                "distortions": {
                    -0.4: -1176.28458753,
                },
                "Unperturbed": -1173.02056574,
            }  # Using dictionary here (rather than file/string), because parsing order
            # is difference on GitHub actions
            assert test_energies == energies

        print("Testing snb-parse non verbose")
        _parse_v_Ti_and_check_output()
        print("Testing snb-parse, -v")
        _parse_v_Ti_and_check_output(verbose=True)
        print("Testing snb-parse with trailing slash")  # e.g. from tab-completion
        result, _, _, _ = self._run_cli(["parse", "-d", f"{defect}/", "-p", self.EXAMPLE_RESULTS])
        assert result.exit_code == 0

        [
            os.remove(f"{self.EXAMPLE_RESULTS}/{defect}/{file}")
            for file in os.listdir(f"{self.EXAMPLE_RESULTS}/{defect}")
            if os.path.isfile(f"{self.EXAMPLE_RESULTS}/{defect}/{file}")
        ]

        # Test when OUTCAR not present in one of the distortion directories
        defect = "vac_1_Ti_0"  # folder in self.VASP_DIR
        self.copy_v_Ti_OUTCARs()
        result, _, _, w = self._run_cli(
            [
                "parse",
                "-d",
                defect,
                "-p",
                self.VASP_DIR,
            ],
        )
        assert w[0].category is UserWarning
        assert str(w[0].message) == "No output file in Bond_Distortion_10.0% directory"
        assert os.path.exists(f"{self.VASP_DIR}/{defect}/{defect}.yaml")
        energies = loadfn(f"{self.VASP_DIR}/{defect}/{defect}.yaml")
        test_energies = {
            "distortions": {-0.4: -1176.28458753},
            "Unperturbed": -1173.02056574,
        }
        assert test_energies == energies
        os.remove(f"{self.VASP_DIR}/{defect}/{defect}.yaml")

        # Test "all" behaviour
        self.tearDown()
        os.mkdir(f"{self.EXAMPLE_RESULTS}/pesky_defects")
        defect = "v_Ti"
        shutil.copytree(
            f"{self.EXAMPLE_RESULTS}/{defect}_0",
            f"{self.EXAMPLE_RESULTS}/pesky_defects/{defect}_-1",
        )
        shutil.copytree(
            f"{self.EXAMPLE_RESULTS}/{defect}_0",
            f"{self.EXAMPLE_RESULTS}/pesky_defects/{defect}_0",
        )
        result, _, _, _ = self._run_cli(
            [
                "parse",
                "-p",
                f"{self.EXAMPLE_RESULTS}/pesky_defects",
            ],
        )
        assert os.path.exists(f"{self.EXAMPLE_RESULTS}/pesky_defects/{defect}_-1/{defect}_-1.yaml")
        assert os.path.exists(f"{self.EXAMPLE_RESULTS}/pesky_defects/{defect}_0/{defect}_0.yaml")

        # Test parsing from inside the defect folder
        defect = "v_Ti"
        os.remove(f"{self.EXAMPLE_RESULTS}/pesky_defects/{defect}_-1/{defect}_-1.yaml")
        os.chdir(f"{self.EXAMPLE_RESULTS}/pesky_defects/{defect}_-1")
        result, _, _, _ = self._run_cli(
            [
                "parse",
            ],
        )
        assert os.path.exists(f"{self.EXAMPLE_RESULTS}/pesky_defects/{defect}_-1/{defect}_-1.yaml")
        os.chdir(file_path)
        shutil.rmtree(f"{self.EXAMPLE_RESULTS}/pesky_defects/")

        # Test when `defect` is present higher up in `path`
        defect_name = "v_Ti_0"
        os.mkdir(f"{self.EXAMPLE_RESULTS}/{defect_name}_defect_folder")
        shutil.copytree(
            f"{self.EXAMPLE_RESULTS}/{defect_name}",
            f"{self.EXAMPLE_RESULTS}/{defect_name}_defect_folder/{defect_name}",
        )
        result, _, _, _ = self._run_cli(
            [
                "parse",
                "-p",
                f"{self.EXAMPLE_RESULTS}/{defect_name}_defect_folder/{defect_name}",
                "-d",
                defect_name,
            ],
        )
        assert os.path.exists(
            f"{self.EXAMPLE_RESULTS}/{defect_name}_defect_folder/{defect_name}/{defect_name}.yaml"
        )

        # test warning when nothing parsed because defect folder not recognised
        os.chdir(self.EXAMPLE_RESULTS)
        result, _, _, w = self._run_cli(["parse", "-d", "defect"], catch_exceptions=True)
        assert any(warning.category is UserWarning for warning in w)
        assert any(
            str(warning.message)
            == "Defect folder 'defect' not found in '.'. Please check these folders and paths."
            for warning in w
        )
        assert not any(os.path.exists(i) for i in os.listdir() if i.endswith(".yaml"))
        os.chdir(file_path)

        # Test warning when run with no arguments in top-level folder
        os.chdir(self.EXAMPLE_RESULTS)
        result, _, _, w = self._run_cli(["parse"], catch_exceptions=True)
        print([str(warning.message) for warning in w])  # for debugging
        assert not any(warning.category is UserWarning for warning in w)
        assert not any(os.path.exists(i) for i in os.listdir() if i.endswith(".yaml"))
        assert os.path.exists("v_Ti_0/v_Ti_0.yaml")  # parsed successfully
        os.chdir(file_path)

        # test ignoring "*High_Energy*" folder(s)
        defect = "v_Ti_0"
        shutil.copytree(
            f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-40.0%",
            f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-20.0%_High_Energy",
        )
        result, _, _, _ = self._run_cli(
            [
                "parse",
                "-d",
                defect,
                "-p",
                self.EXAMPLE_RESULTS,
            ],
        )
        energies = loadfn(f"{self.EXAMPLE_RESULTS}/{defect}/{defect}.yaml")
        assert test_energies == energies  # no Bond_Distortion_-20.0% results
        [
            os.remove(f"{self.EXAMPLE_RESULTS}/{defect}/{file}")
            for file in os.listdir(f"{self.EXAMPLE_RESULTS}/{defect}")
            if os.path.isfile(f"{self.EXAMPLE_RESULTS}/{defect}/{file}")
        ]
        shutil.rmtree(f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-20.0%_High_Energy")

        # test parsing energies of calculations that still haven't converged
        defect = "v_Ti_0"
        shutil.copytree(
            f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-40.0%",
            f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-20.0%_not_converged",
        )
        with open(
            f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-20.0%_not_converged/OUTCAR",
        ) as f:
            lines = f.readlines()
            truncated = lines[:5000]

        with open(
            f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-20.0%_not_converged/OUTCAR",
            "w+",
        ) as trout:
            for line in truncated:
                trout.write(line)
        result, _, _, _ = self._run_cli(
            [
                "parse",
                "-d",
                defect,
                "-p",
                self.EXAMPLE_RESULTS,
            ],
        )
        energies = loadfn(f"{self.EXAMPLE_RESULTS}/{defect}/{defect}.yaml")
        assert test_energies != energies  # Bond_Distortion_-20.0%_not_converged now included
        not_converged_energies = copy.deepcopy(test_energies)
        not_converged_energies["distortions"].update(
            {"Bond_Distortion_-20.0%_not_converged": -1110.37833497}
        )
        assert not_converged_energies == energies  # Bond_Distortion_-20.0%_not_converged now included
        # test print statement about not being fully relaxed
        assert "Bond_Distortion_-20.0%_not_converged for v_Ti_0 is not fully relaxed" in result.output
        [
            os.remove(f"{self.EXAMPLE_RESULTS}/{defect}/{file}")
            for file in os.listdir(f"{self.EXAMPLE_RESULTS}/{defect}")
            if os.path.isfile(f"{self.EXAMPLE_RESULTS}/{defect}/{file}")
        ]
        shutil.rmtree(f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-20.0%_not_converged")

        # test parsing energies of residual-forces calculations
        defect = "v_Ti_0"
        shutil.copytree(
            f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-40.0%",
            f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-20.0%_residual_forces",
        )
        residual_forces_outcar_string = (
            ("""
                    energy  without entropy=      675.21988502  energy(sigma->0) =    -675.21988502
                """ * 70)
            + "\nShakeNBreak: At least 50 ionic steps and energy change < 2 meV for this defect, "
            "considering this converged.\n"
        )
        with open(
            f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-20.0%_residual_forces/OUTCAR",
            "w+",
        ) as f:
            f.write(residual_forces_outcar_string)

        result, _, _, _ = self._run_cli(
            [
                "parse",
                "-d",
                defect,
                "-p",
                self.EXAMPLE_RESULTS,
            ],
        )
        energies = loadfn(f"{self.EXAMPLE_RESULTS}/{defect}/{defect}.yaml")
        assert test_energies != energies  # Bond_Distortion_-20.0%_residual_forces now included
        residual_forces_energies = copy.deepcopy(test_energies)
        residual_forces_energies["distortions"].update(
            {"Bond_Distortion_-20.0%_residual_forces": -675.21988502}
        )
        assert residual_forces_energies == energies  # Bond_Distortion_-20.0%_residual_forces now included
        # test no print statement about not being fully relaxed
        print(result.output)
        with open(
            f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-20.0%_residual_forces/OUTCAR",
            "r+",
        ) as f:
            print(f.readlines())
        assert "not fully relaxed" not in result.output
        [
            os.remove(f"{self.EXAMPLE_RESULTS}/{defect}/{file}")
            for file in os.listdir(f"{self.EXAMPLE_RESULTS}/{defect}")
            if os.path.isfile(f"{self.EXAMPLE_RESULTS}/{defect}/{file}")
        ]
        shutil.rmtree(f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-20.0%_residual_forces")

        # test warning when all parsed distortions are >0.1 eV higher energy than unperturbed
        defect = "v_Ti_+3"
        shutil.copytree(
            f"{self.EXAMPLE_RESULTS}/v_Ti_0",
            f"{self.EXAMPLE_RESULTS}/{defect}",
        )
        high_energy_outcar_string = """
        energy  without entropy=      -675.21988502  energy(sigma->0) =      -675.21988502
        """  # unperturbed final energy is -1173.02056574 eV
        with open(
            f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-40.0%/OUTCAR",
            "w+",
        ) as f:
            f.write(high_energy_outcar_string)

        result, _, _, w = self._run_cli(
            [
                "parse",
                "-d",
                defect,
                "-p",
                self.EXAMPLE_RESULTS,
            ],
        )
        energies = loadfn(f"{self.EXAMPLE_RESULTS}/{defect}/{defect}.yaml")
        high_energies_dict = {
            "distortions": {-0.4: -675.21988502},
            "Unperturbed": -1173.02056574,
        }  # energies still parsed despite being high and not converged (like myself)
        assert high_energies_dict == energies  # energies still parsed, but all high energy
        # test print statement about not being fully relaxed
        assert "Bond_Distortion_-40.0% for v_Ti_+3 is not fully relaxed" in result.output
        print([str(warning.message) for warning in w])  # for debugging
        assert len([i for i in w if i.category is UserWarning]) == 1
        assert any(
            f"All distortions parsed for {defect} are >0.1 eV higher energy than unperturbed, indicating"
            " problems with the relaxations. You should first check if the calculations finished ok for"
            " this defect species and if this defect charge state is reasonable (often this is the result"
            " of an unreasonable charge state). If both checks pass, you likely need to adjust the"
            " `stdev` rattling parameter (can occur for hard/ionic/magnetic materials); see"
            " https://shakenbreak.readthedocs.io/en/latest/Tips.html#hard-ionic-magnetic-materials\nThis"
            " often indicates a complex PES with multiple minima, thus energy-lowering distortions"
            " particularly likely, so important to test with reduced `stdev`!" == str(i.message)
            for i in w
            if i.category is UserWarning
        )
        shutil.rmtree(f"{self.EXAMPLE_RESULTS}/{defect}")

        # test warning when all parsed distortions are <-0.1 eV lower energy than unperturbed
        defect = "v_Ti_+3"
        shutil.copytree(
            f"{self.EXAMPLE_RESULTS}/v_Ti_0",
            f"{self.EXAMPLE_RESULTS}/{defect}",
        )
        low_energy_outcar_string = """
                energy  without entropy=      -1175.0  energy(sigma->0) =      -1175.0
                """  # unperturbed final energy is -1173.02056574 eV
        with open(
            f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-40.0%/OUTCAR",
            "w+",
        ) as f:
            f.write(low_energy_outcar_string)

        result, _, _, w = self._run_cli(
            [
                "parse",
                "-d",
                defect,
                "-p",
                self.EXAMPLE_RESULTS,
            ],
        )
        energies = loadfn(f"{self.EXAMPLE_RESULTS}/{defect}/{defect}.yaml")
        low_energies_dict = {
            "distortions": {-0.4: -1175.0},
            "Unperturbed": -1173.02056574,
        }  # energies still parsed despite being odd
        assert low_energies_dict == energies  # energies still parsed
        # test print statement about not being fully relaxed
        assert "Bond_Distortion_-40.0% for v_Ti_+3 is not fully relaxed" in result.output
        assert len([i for i in w if i.category is UserWarning]) == 0  # no warning when
        # <2 parsed distortions

        shutil.copytree(
            f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-40.0%",
            f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_40.0%",
        )
        shutil.copytree(
            f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-40.0%",
            f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_0.0%",
        )  # now 3 parsed distortions with energies <-0.1 eV lower than unperturbed

        result, _, _, w = self._run_cli(
            [
                "parse",
                "-d",
                defect,
                "-p",
                self.EXAMPLE_RESULTS,
            ],
        )
        energies = loadfn(f"{self.EXAMPLE_RESULTS}/{defect}/{defect}.yaml")
        low_energies_dict = {
            "distortions": {-0.4: -1175.0, 0.0: -1175.0, 0.4: -1175.0},
            "Unperturbed": -1173.02056574,
        }  # energies still parsed despite being odd
        assert low_energies_dict == energies  # energies still parsed
        # test print statement about not being fully relaxed
        assert "Bond_Distortion_-40.0% for v_Ti_+3 is not fully relaxed" in result.output
        assert any(
            f"All distortions parsed for {defect} are <-0.1 eV lower energy than unperturbed. If this"
            " happens for multiple defects/charge states, it can indicate that a bulk phase"
            " transformation is occurring within your defect supercell. If so, see"
            " https://shakenbreak.readthedocs.io/en/latest/Tips.html#bulk-phase-transformations for"
            " advice on dealing with this phenomenon." == str(i.message)
            for i in w
            if i.category is UserWarning
        )
        shutil.rmtree(f"{self.EXAMPLE_RESULTS}/{defect}")

        # test warning when all distortions have been renamed to "*High_Energy*"
        defect = "v_Ti_+3"
        shutil.copytree(
            f"{self.EXAMPLE_RESULTS}/v_Ti_0",
            f"{self.EXAMPLE_RESULTS}/{defect}",
        )
        shutil.move(
            f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-40.0%",
            f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-40.0%_High_Energy",
        )
        [
            os.remove(f"{self.EXAMPLE_RESULTS}/{defect}/{file}")
            for file in os.listdir(f"{self.EXAMPLE_RESULTS}/{defect}")
            if os.path.isfile(f"{self.EXAMPLE_RESULTS}/{defect}/{file}")
        ]  # remove yaml files so we reparse the energies
        result, _, _, w = self._run_cli(
            [
                "parse",
                "-d",
                defect,
                "-p",
                self.EXAMPLE_RESULTS,
            ],
        )
        assert (  # yaml file still created, but also warning shown
            os.path.exists(f"{self.EXAMPLE_RESULTS}/{defect}/{defect}.yaml")
        )
        # test print statement about not being fully relaxed
        assert "not fully relaxed" not in result.output
        assert len([i for i in w if i.category is UserWarning]) == 1
        assert any(
            f"All distortions for {defect} gave positive energies or forces errors, indicating problems"
            " with these relaxations. You should first check that no user INCAR setting is causing this"
            " issue. If not, you likely need to adjust the `stdev` rattling parameter (can occur for"
            " hard/ionic/magnetic materials); see"
            " https://shakenbreak.readthedocs.io/en/latest/Tips.html#hard-ionic-magnetic-materials."
            == str(i.message)
            for i in w
            if i.category is UserWarning
        )
        shutil.rmtree(f"{self.EXAMPLE_RESULTS}/{defect}")

    def test_parse_codes(self):
        """Test parse() function when using codes different from VASP."""
        defect = "vac_1_Cd_0"

        # CP2K
        code = "cp2k"
        _result, _, _, _ = self._run_cli(
            [
                "parse",
                "-d",
                defect,
                "-p",
                f"{self.DATA_DIR}/{code}",
                "--code",
                code,
            ],
        )
        assert os.path.exists(f"{self.DATA_DIR}/{code}/{defect}/{defect}.yaml")
        with (
            open(f"{self.DATA_DIR}/{code}/{defect}/test_{defect}.yaml") as test,
            open(f"{self.DATA_DIR}/{code}/{defect}/{defect}.yaml") as new,
        ):
            test_yaml = yaml.safe_load(test)
            new_yaml = yaml.safe_load(new)
        # for updating file, due to small numerical updates etc:
        # shutil.copyfile(
        #     f"{self.DATA_DIR}/{code}/{defect}/{defect}.yaml",
        #     f"{self.DATA_DIR}/{code}/{defect}/test_{defect}.yaml",
        # )
        assert test_yaml == new_yaml
        os.remove(f"{self.DATA_DIR}/{code}/{defect}/{defect}.yaml")

        # CASTEP
        code = "castep"
        _result, _, _, _ = self._run_cli(
            [
                "parse",
                "-d",
                defect,
                "-p",
                f"{self.DATA_DIR}/{code}",
                "--code",
                code,
            ],
        )
        assert os.path.exists(f"{self.DATA_DIR}/{code}/{defect}/{defect}.yaml")
        with (
            open(f"{self.DATA_DIR}/{code}/{defect}/test_{defect}.yaml") as test,
            open(f"{self.DATA_DIR}/{code}/{defect}/{defect}.yaml") as new,
        ):
            test_yaml = yaml.safe_load(test)
            new_yaml = yaml.safe_load(new)
        assert test_yaml == new_yaml
        os.remove(f"{self.DATA_DIR}/{code}/{defect}/{defect}.yaml")

        # Espresso
        code = "quantum_espresso"
        _result, _, _, _ = self._run_cli(
            [
                "parse",
                "-d",
                defect,
                "-p",
                f"{self.DATA_DIR}/{code}",
                "--code",
                "espresso",
            ],
        )
        assert os.path.exists(f"{self.DATA_DIR}/{code}/{defect}/{defect}.yaml")
        with (
            open(f"{self.DATA_DIR}/{code}/{defect}/test_{defect}.yaml") as test,
            open(f"{self.DATA_DIR}/{code}/{defect}/{defect}.yaml") as new,
        ):
            test_yaml = yaml.safe_load(test)
            new_yaml = yaml.safe_load(new)
        # for updating file, due to small numerical updates etc:
        # shutil.copyfile(
        #     f"{self.DATA_DIR}/{code}/{defect}/{defect}.yaml",
        #     f"{self.DATA_DIR}/{code}/{defect}/test_{defect}.yaml",
        # )
        assert test_yaml == new_yaml
        os.remove(f"{self.DATA_DIR}/{code}/{defect}/{defect}.yaml")

        # FHI-aims
        code = "fhi_aims"
        _result, _, _, _ = self._run_cli(
            [
                "parse",
                "-d",
                defect,
                "-p",
                f"{self.DATA_DIR}/{code}",
                "--code",
                "fhi-aims",
            ],
        )
        assert os.path.exists(f"{self.DATA_DIR}/{code}/{defect}/{defect}.yaml")
        with (
            open(f"{self.DATA_DIR}/{code}/{defect}/test_{defect}.yaml") as test,
            open(f"{self.DATA_DIR}/{code}/{defect}/{defect}.yaml") as new,
        ):
            test_yaml = yaml.safe_load(test)
            new_yaml = yaml.safe_load(new)
        assert test_yaml == new_yaml
        os.remove(f"{self.DATA_DIR}/{code}/{defect}/{defect}.yaml")

        # ASE
        code = "ase"
        _result, _, _, _ = self._run_cli(
            [
                "parse",
                "-d",
                defect,
                "-p",
                f"{self.DATA_DIR}/{code}",
                "--code",
                code,
            ],
        )
        assert os.path.exists(f"{self.DATA_DIR}/{code}/{defect}/{defect}.yaml")
        with (
            open(f"{self.DATA_DIR}/{code}/{defect}/test_{defect}.yaml") as test,
            open(f"{self.DATA_DIR}/{code}/{defect}/{defect}.yaml") as new,
        ):
            test_yaml = yaml.safe_load(test)
            new_yaml = yaml.safe_load(new)
        # for updating file, due to small numerical updates etc:
        # shutil.copyfile(
        #     f"{self.DATA_DIR}/{code}/{defect}/{defect}.yaml",
        #     f"{self.DATA_DIR}/{code}/{defect}/test_{defect}.yaml",
        # )
        assert test_yaml == new_yaml
        os.remove(f"{self.DATA_DIR}/{code}/{defect}/{defect}.yaml")

    def test_analyse(self):
        """Test analyse() function."""
        defect = "v_Ti_0"
        with open(f"{self.EXAMPLE_RESULTS}/{defect}/{defect}.yaml", "w") as f:
            f.write("")
        result, _, _, _ = self._run_cli(
            [
                "analyse",
                "-d",
                defect,
                "-p",
                self.EXAMPLE_RESULTS,
            ],
        )
        assert "Comparing structures to Unperturbed..." in result.output
        assert f"Saved results to {self.EXAMPLE_RESULTS}/{defect}/{defect}.csv" in result.output
        with open(f"{self.EXAMPLE_RESULTS}/{defect}/{defect}.csv", encoding="utf-8") as f:
            file = f.read()
        csv_content = (
            ",Bond Distortion,Σ{Displacements} (Å),Max Distance (Å),Δ Energy (eV)\n"
            "0,-0.4,5.315,0.88,-3.26\n"
            "1,Unperturbed,0.0,0.0,0.0\n"
        )

        assert csv_content == file

        # test with distorted structure as reference:
        result = self._run_cli(["analyse", "-d", defect, "-p", self.EXAMPLE_RESULTS, "-ref", "-0.4"])[0]
        assert "Comparing structures to -40.0% bond distorted structure..." in result.output
        [
            os.remove(f"{self.EXAMPLE_RESULTS}/{defect}/{file}")
            for file in os.listdir(f"{self.EXAMPLE_RESULTS}/{defect}")
            if os.path.isfile(f"{self.EXAMPLE_RESULTS}/{defect}/{file}")
        ]

        # Test 'all' behaviour
        os.mkdir(f"{self.EXAMPLE_RESULTS}/pesky_defects")
        defect_name = "v_Ti_-1"
        shutil.copytree(
            f"{self.EXAMPLE_RESULTS}/v_Ti_0",
            f"{self.EXAMPLE_RESULTS}/pesky_defects/{defect_name}",
        )
        shutil.copytree(
            f"{self.EXAMPLE_RESULTS}/v_Ti_0",
            f"{self.EXAMPLE_RESULTS}/pesky_defects/v_Ti_0",
        )
        result, _, _, _ = self._run_cli(
            [
                "analyse",
                "-p",
                f"{self.EXAMPLE_RESULTS}/pesky_defects",
            ],
        )
        assert os.path.exists(f"{self.EXAMPLE_RESULTS}/pesky_defects/{defect_name}/{defect_name}.csv")
        assert os.path.exists(f"{self.EXAMPLE_RESULTS}/pesky_defects/v_Ti_0/v_Ti_0.csv")
        shutil.rmtree(f"{self.EXAMPLE_RESULTS}/pesky_defects/{defect_name}/Bond_Distortion_-40.0%")
        result, _, _, w = self._run_cli(
            ["analyse", "-p", f"{self.EXAMPLE_RESULTS}/pesky_defects", "-ref", "-0.4"]
        )
        assert any(f"Skipping {defect_name}." in str(warning.message) for warning in w)
        assert f"Saved results to {self.EXAMPLE_RESULTS}/pesky_defects/v_Ti_0/v_Ti_0.csv" in result.output
        shutil.rmtree(f"{self.EXAMPLE_RESULTS}/pesky_defects/")
        # Test non-existent defect
        name = "v_Ti_-2"
        result, _, _, _ = self._run_cli(
            [
                "analyse",
                "--defect",
                name,
                "-p",
                f"{self.EXAMPLE_RESULTS}",
            ],
            catch_exceptions=True,
        )
        assert (
            f"Could not analyse defect '{name}' in directory '{self.EXAMPLE_RESULTS}'. Please either"
            " specify a defect to analyse (with option --defect), run from within a single defect"
            " directory (without setting --defect) or run from the top-level directory to analyse all"
            " defects in the specified/current directory." in str(result.exception)
        )

        # Test when `defect` is present higher up in `path`
        defect = "v_Ti_0"
        if not os.path.exists(f"{self.EXAMPLE_RESULTS}/{defect}_defect_folder"):
            os.mkdir(f"{self.EXAMPLE_RESULTS}/{defect}_defect_folder")
        shutil.copytree(
            f"{self.EXAMPLE_RESULTS}/{defect}",
            f"{self.EXAMPLE_RESULTS}/{defect}_defect_folder/{defect}",
        )
        with open(f"{self.EXAMPLE_RESULTS}/{defect}_defect_folder/{defect}/{defect}.yaml", "w") as f:
            f.write("")
        result, _, _, _ = self._run_cli(
            [
                "analyse",
                "-d",
                defect,
                "-p",
                f"{self.EXAMPLE_RESULTS}/{defect}_defect_folder/{defect}",
            ],
        )
        assert "Comparing structures to Unperturbed..." in result.output
        assert (
            f"Saved results to {self.EXAMPLE_RESULTS}/{defect}_defect_folder/{defect}/{defect}.csv"
            in result.output
        )
        with open(
            f"{self.EXAMPLE_RESULTS}/{defect}_defect_folder/{defect}/{defect}.csv", encoding="utf-8"
        ) as f:
            file = f.read()
        csv_content = (
            ",Bond Distortion,Σ{Displacements} (Å),Max Distance (Å),Δ Energy (eV)\n"
            "0,-0.4,5.315,0.88,-3.26\n"
            "1,Unperturbed,0.0,0.0,0.0\n"
        )

        assert csv_content == file
        self.tearDown()

        # Test analysing from inside the defect folder
        os.chdir(self.VASP_TIO2_DATA_DIR)
        self.copy_v_Ti_OUTCARs()
        defect_name = "vac_1_Ti_0"
        result, _, _, w = self._run_cli(
            [
                "analyse",
            ],
            catch_exceptions=True,
        )
        assert any(warning.category is UserWarning for warning in w)
        assert any(
            str(warning.message) == "No output file in Bond_Distortion_10.0% directory" for warning in w
        )
        assert "Comparing structures to Unperturbed..." in result.output
        csv_path = f"{os.path.dirname(os.getcwd())}/{defect_name}/{defect_name}.csv"  # as printed by CLI
        assert f"Saved results to {csv_path}" in result.output
        assert os.path.exists(f"{defect_name}.csv")
        assert os.path.exists(f"{defect_name}.yaml")
        os.remove(f"{defect_name}.csv")
        os.remove(f"{defect_name}.yaml")
        os.chdir(file_path)

        # Test no exception when run with no arguments in top-level folder
        os.chdir(self.EXAMPLE_RESULTS)
        result, _, _, _ = self._run_cli(["analyse"])
        assert result.output.count("Saved results to") == result.output.count("\nAnalysing ")  # no repeats
        assert not any(os.path.exists(i) for i in os.listdir() if i.endswith((".csv", ".yaml")))
        assert os.path.exists("v_Ti_0/v_Ti_0.csv")  # parsed successfully
        os.chdir(file_path)

        with CliRunner().isolated_filesystem():  # top-level folder with no defect folders
            result, _, _, _ = self._run_cli(["analyse"])
        assert result.exit_code == 0

    def test_plot(self):
        """Test plot() function."""
        # Test the following options:
        # --defect, --path, --format,  --units, --colorbar, --metric, --no_title, --verbose
        defect_name = "v_Ti"
        defect = "v_Ti_0"
        result, _stdout, _stderr, w = self._run_cli(
            [
                "plot",
                "-d",
                defect,
                "-p",
                self.EXAMPLE_RESULTS,
                "--units",
                "meV",
                "--format",
                "png",
                "--colorbar",
                "--metric",
                "disp",
                "-nt",  # No title
                "-v",
            ],
        )
        assert (
            f"{defect}: Energy difference between minimum, found with -0.4 bond distortion, and"
            " unperturbed: -3.26 eV." in result.output
        )  # verbose output
        assert f"Plot saved to {defect_name}_0/{defect_name}_0.png" in result.output
        assert w[0].category is UserWarning
        assert (
            f"Path {self.EXAMPLE_RESULTS}/distortion_metadata.json or"
            f" {self.EXAMPLE_RESULTS}/{defect}/distortion_metadata.json not found. Will not parse its"
            " contents (to specify which neighbour atoms were distorted in plot text)."
            == str(w[0].message)
        )
        assert os.path.exists(os.path.join(self.EXAMPLE_RESULTS, defect, defect + ".png"))
        # Figures are compared in the local test since on Github Actions images are saved
        # with a different size (raising error when comparing).
        self.tearDown()
        [
            os.remove(os.path.join(self.EXAMPLE_RESULTS, defect, file))
            for file in os.listdir(os.path.join(self.EXAMPLE_RESULTS, defect))
            if "yaml" in file or "png" in file
        ]

        # test with new doped naming
        defect = "Te_i_Td_Te2.83_+2"
        shutil.copytree(f"{self.EXAMPLE_RESULTS}/v_Ti_0", f"{self.EXAMPLE_RESULTS}/{defect}")
        result, _, _, w = self._run_cli(
            [
                "plot",
                "-d",
                defect,
                "-p",
                self.EXAMPLE_RESULTS,
                "-v",
            ],
        )
        assert (
            f"{defect}: Energy difference between minimum, found with -0.4 bond distortion, and"
            " unperturbed: -3.26 eV." in result.output
        )  # verbose output
        assert f"Plot saved to {defect}/{defect}.png" in result.output
        assert w[0].category is UserWarning
        assert (
            f"Path {self.EXAMPLE_RESULTS}/distortion_metadata.json or"
            f" {self.EXAMPLE_RESULTS}/{defect}/distortion_metadata.json not found. Will not parse its"
            " contents (to specify which neighbour atoms were distorted in plot text)."
            == str(w[0].message)
        )
        assert os.path.exists(os.path.join(self.EXAMPLE_RESULTS, defect, defect + ".png"))
        self.tearDown()

        # Test 'all' behaviour, with the distortion_metadata.json file present to parse number of
        # distorted neighbours and their identities
        defect = "v_Ti_0"
        defect_name = "v_Ti"
        fake_distortion_metadata = {
            "defects": {
                "v_Cd": {
                    "charges": {
                        "0": {
                            "num_nearest_neighbours": 2,
                            "distorted_atoms": [[33, "Te"], [42, "Te"]],
                        },
                        "-1": {
                            "num_nearest_neighbours": 1,
                            "distorted_atoms": [
                                [33, "Te"],
                            ],
                        },
                    }
                },
                "v_Ti": {
                    "charges": {
                        "0": {
                            "num_nearest_neighbours": 3,
                            "distorted_atoms": [[33, "O"], [42, "O"], [40, "O"]],
                        },
                    }
                },
            }
        }
        with open(f"{self.EXAMPLE_RESULTS}/distortion_metadata.json", "w") as f:
            f.write(json.dumps(fake_distortion_metadata, indent=4))
        result, _, _, w = self._run_cli(
            [
                "plot",
                "-p",
                self.EXAMPLE_RESULTS,
                "-f",
                "png",
            ],
        )
        assert os.path.exists(os.path.join(self.EXAMPLE_RESULTS, f"{defect_name}_0/{defect_name}_0.png"))
        assert os.path.exists(os.path.join(self.EXAMPLE_RESULTS, "v_Cd_0/v_Cd_0.png"))
        assert os.path.exists(os.path.join(self.EXAMPLE_RESULTS, "v_Cd_-1/v_Cd_-1.png"))
        for warning in w:  # distortion_metadata file is present
            assert (  # no distortion_metadata.json warning
                "Will not parse its contents (to specify which neighbour atoms were "
                "distorted in plot text)." not in str(warning.message)
            )
        [
            os.remove(os.path.join(self.EXAMPLE_RESULTS, defect, file))
            for file in os.listdir(os.path.join(self.EXAMPLE_RESULTS, defect))
            if "yaml" in file
        ]
        os.remove(f"{self.EXAMPLE_RESULTS}/distortion_metadata.json")
        # Figures are compared in the local test.

        # Test plotting from inside the defect folder
        os.chdir(f"{self.EXAMPLE_RESULTS}/{defect}")  # vac_1_Ti_0
        result, _, _, w = self._run_cli(
            [
                "plot",
            ],
        )
        assert (
            f"{defect}: Energy difference between minimum, found with -0.4 bond distortion, and"
            " unperturbed: -3.26 eV." not in result.output
        )  # non-verbose output
        assert "Plot saved to v_Ti_0/v_Ti_0.png" not in result.output  # non-verbose
        assert len([warning for warning in w if warning.category is UserWarning]) == 0  # non-verbose
        assert not any(
            "distortion_metadata.json" in str(warning.message) for warning in w
        )  # no distortion_metadata.json warning with non-verbose option
        assert os.path.exists("./v_Ti_0.png")
        assert os.path.exists("./v_Ti_0.yaml")
        # Figures are compared in the local test since on Github Actions images are saved
        # with a different size (raising error when comparing).
        [
            os.remove(os.path.join(os.getcwd(), file))
            for file in os.listdir(os.getcwd())
            if "yaml" in file or "png" in file
        ]
        self.tearDown()

        # Test when `defect` is present higher up in `path`
        os.chdir(file_path)
        defect_name = "v_Ti_0"
        os.mkdir(f"{self.EXAMPLE_RESULTS}/{defect_name}_defect_folder")
        shutil.copytree(
            f"{self.EXAMPLE_RESULTS}/{defect_name}",
            f"{self.EXAMPLE_RESULTS}/{defect_name}_defect_folder/{defect_name}",
        )
        result, _, _, w = self._run_cli(
            [
                "plot",
                "-p",
                f"{self.EXAMPLE_RESULTS}/{defect_name}_defect_folder/{defect_name}",
                "-d",
                defect_name,
                "-cb",
                "-v",
            ],
        )
        assert (
            f"{defect}: Energy difference between minimum, found with -0.4 bond distortion, and"
            " unperturbed: -3.26 eV." in result.output
        )  # verbose output
        assert "Plot saved to v_Ti_0/v_Ti_0.png" in result.output  # verbose
        assert len([warning for warning in w if warning.category is UserWarning]) == 1  # verbose
        assert any(  # verbose
            f"Path {self.EXAMPLE_RESULTS}"
            f"/{defect_name}_defect_folder/distortion_metadata.json or "
            f"{self.EXAMPLE_RESULTS}/"
            f"{defect_name}_defect_folder/v_Ti_0/distortion_metadata.json not found. "
            "Will not parse its contents (to specify which neighbour atoms were "
            "distorted in plot text)." == str(warning.message)
            for warning in w
        )
        assert os.path.exists(
            f"{self.EXAMPLE_RESULTS}/{defect_name}_defect_folder/{defect_name}/v_Ti_0.png"
        )
        assert os.path.exists(
            f"{self.EXAMPLE_RESULTS}/{defect_name}_defect_folder/{defect_name}/v_Ti_0.yaml"
        )

        # test distortion_metadata parsed fine when in defect folder (not above):
        with open(
            f"{self.EXAMPLE_RESULTS}/{defect_name}_defect_folder/{defect_name}/distortion_metadata.json",
            "w",
        ) as f:
            f.write(json.dumps(fake_distortion_metadata, indent=4))
        result, _, _, w = self._run_cli(
            [
                "plot",
                "-p",
                f"{self.EXAMPLE_RESULTS}/{defect_name}_defect_folder",
                "-d",
                defect_name,
                "-cb",
                "-v",
            ],
        )
        assert (
            len([warning for warning in w if warning.category is UserWarning]) == 0
        )  # verbose, but no distortion_metadata warning
        assert os.path.exists(
            f"{self.EXAMPLE_RESULTS}/{defect_name}_defect_folder/{defect_name}/v_Ti_0.png"
        )

        self.tearDown()

        # Test no exception when run with no arguments in top-level folder
        os.chdir(self.EXAMPLE_RESULTS)
        result, _, _, _ = self._run_cli(["plot", "-v"])
        assert "Plot saved to v_Ti_0/v_Ti_0.png" in result.output
        assert os.path.exists("v_Ti_0/v_Ti_0.png")  # parsed successfully
        self.tearDown()

        # Test 'all' behaviour, with --min_energy option
        result, _, _, _ = self._run_cli(
            [
                "plot",
                "-min",
                "1",
                "-p",
                self.EXAMPLE_RESULTS,
                "-f",
                "png",
            ],
        )
        defect = "v_Ti_0"
        assert (  # energy diff of 3.2 eV larger than min_energy
            os.path.exists(os.path.join(self.EXAMPLE_RESULTS, f"{defect}/{defect}.png"))
        )
        assert (  # energy diff of 0.75 eV less than min_energy
            not os.path.exists(os.path.join(self.EXAMPLE_RESULTS, "v_Cd_0/v_Cd_0.png"))
        )
        assert (  # energy diff of 0.9 eV less than min_energy
            not os.path.exists(os.path.join(self.EXAMPLE_RESULTS, "v_Cd_-s0_1/v_Cd_-1.png"))
        )
        [
            os.remove(os.path.join(self.EXAMPLE_RESULTS, defect, file))
            for file in os.listdir(os.path.join(self.EXAMPLE_RESULTS, defect))
            if "yaml" in file
        ]

    def test_regenerate(self):
        """Test regenerate() function."""
        result, _, _, w = self._run_cli(
            [
                "regenerate",
                "-p",
                self.EXAMPLE_RESULTS,
                "-v",
            ],
        )
        defect = "v_Cd"  # in example results
        non_ignored_warnings = [warning for warning in w if "Subfolders with" not in str(warning.message)]
        print([str(i) for i in non_ignored_warnings])  # for debugging
        assert len([warning for warning in non_ignored_warnings if warning.category is UserWarning]) == 0

        assert "Comparing structures to specified ref_structure (Cd31 Te32)..." in result.output
        assert "Comparing and pruning defect structures across charge states..." in result.output
        assert (
            "Writing low-energy distorted structure to"
            f" {self.EXAMPLE_RESULTS}/{defect}_0/Bond_Distortion_20.0%_from_-1\n" in result.output
        )
        assert (
            "Writing low-energy distorted structure to"
            f" {self.EXAMPLE_RESULTS}/{defect}_-2/Bond_Distortion_20.0%_from_-1\n" in result.output
        )
        assert (
            "Writing low-energy distorted structure to"
            f" {self.EXAMPLE_RESULTS}/{defect}_-1/Bond_Distortion_-60.0%_from_0\n" in result.output
        )
        vac_ti = "v_Ti"
        assert (  # now we run io.parse_energies() if energy file not present
            f"No data parsed for {vac_ti}_0. This species will be skipped and will not be included"
            " in the low_energy_defects charge state lists (and so energy lowering distortions"
            " found for other charge states will not be applied for this species)." not in result.output
        )
        assert f"Parsing {vac_ti}_0..." in result.output
        assert (
            f"{vac_ti}_0: Energy difference between minimum, found with -0.4 bond distortion, and"
            " unperturbed: -3.26 eV." in result.output
        )
        assert (
            f"Energy lowering distortion found for {vac_ti} with charge 0. Adding to low_energy_defects"
            " dictionary." in result.output
        )
        self.tearDown()  # Remove generated files

        # test "*High_Energy*" ignored and doesn't cause errors
        if not os.path.exists(
            os.path.join(self.EXAMPLE_RESULTS, f"{defect}_0/Bond_Distortion_-48.0%_High_Energy")
        ):
            shutil.copytree(
                os.path.join(self.EXAMPLE_RESULTS, f"{defect}_0/Bond_Distortion_-60.0%"),
                os.path.join(
                    self.EXAMPLE_RESULTS,
                    f"{defect}_0/Bond_Distortion_-48.0%_High_Energy",
                ),
            )
        result, _, _, w = self._run_cli(
            [
                "regenerate",
                "-p",
                self.EXAMPLE_RESULTS,
                "-v",
            ],
        )
        non_ignored_warnings = [warning for warning in w if "Subfolders with" not in str(warning.message)]
        assert len([warning for warning in non_ignored_warnings if warning.category is UserWarning]) == 0
        assert any(
            "Subfolders with VASP input files (['INCAR', 'KPOINTS', 'POTCAR'] not found in "
            f"{self.EXAMPLE_RESULTS}/{defect}_-2, so just writing distorted POSCAR file to "
            f"{self.EXAMPLE_RESULTS}/{defect}_-2/Bond_Distortion_-60.0%_from_0 directory."
            in str(warning.message)
            for warning in w
        )

        assert "Comparing structures to specified ref_structure (Cd31 Te32)..." in result.output
        assert "Comparing and pruning defect structures across charge states..." in result.output
        assert (
            "Writing low-energy distorted structure to"
            f" {self.EXAMPLE_RESULTS}/{defect}_0/Bond_Distortion_20.0%_from_-1\n" in result.output
        )
        assert "High_Energy" not in result.output

        # test FileNotFoundError raised when no defect folders found
        os.chdir(self.DATA_DIR)
        result, _, _, _ = self._run_cli(
            [
                "regenerate",
                "-v",
            ],
            catch_exceptions=True,
        )
        assert (
            f"No defect folders found in directory '{self.DATA_DIR}'. Please check the directory contains"
            " defect folders with names ending in a charge state after an underscore (e.g. `vac_1_Cd_0`"
            " or `Va_Cd_0` etc)." in str(result.exception)
        )
        assert result.exception.__class__ is FileNotFoundError
        self.tearDown()

    def test_groundstate(self):
        """Test groundstate() function."""
        # Test default behaviour
        defect = "vac_1_Cd_0"
        result, _, _, _ = self._run_cli(
            [
                "groundstate",
                "-p",
                self.VASP_CDTE_DATA_DIR,
            ],
        )
        assert os.path.exists(f"{self.VASP_CDTE_DATA_DIR}/{defect}/Groundstate/POSCAR")
        assert (
            f"{defect}: Ground state structure (found with -0.55 distortion) saved to"
            f" {self.VASP_CDTE_DATA_DIR}/{defect}/Groundstate/POSCAR" in result.output
        )
        gs_structure = Structure.from_file(f"{self.VASP_CDTE_DATA_DIR}/{defect}/Groundstate/POSCAR")
        assert gs_structure == self.V_Cd_minus0pt55_CONTCAR_struc
        if_present_rm(f"{self.VASP_CDTE_DATA_DIR}/{defect}/Groundstate")

        # Test keywords: groundstate_filename and directory
        result, _, _, _ = self._run_cli(
            [
                "groundstate",
                "-p",
                self.VASP_CDTE_DATA_DIR,
                "-d",
                "My_Groundstate",
                "--groundstate_filename",
                "Groundstate_CONTCAR",
            ],
        )
        assert os.path.exists(f"{self.VASP_CDTE_DATA_DIR}/{defect}/My_Groundstate/Groundstate_CONTCAR")
        assert (
            f"{defect}: Ground state structure (found with -0.55 distortion) saved to"
            f" {self.VASP_CDTE_DATA_DIR}/{defect}/My_Groundstate/Groundstate_CONTCAR" in result.output
        )
        gs_structure = Structure.from_file(
            f"{self.VASP_CDTE_DATA_DIR}/{defect}/My_Groundstate/Groundstate_CONTCAR"
        )
        assert gs_structure == self.V_Cd_minus0pt55_CONTCAR_struc
        if_present_rm(f"{self.VASP_CDTE_DATA_DIR}/{defect}/My_Groundstate")

        # Test non existent structure file
        result, _, _, _ = self._run_cli(
            [
                "groundstate",
                "-p",
                self.VASP_CDTE_DATA_DIR,
                "--structure_filename",
                "Fake_structure",
            ],
            catch_exceptions=True,
        )
        assert not os.path.exists(f"{self.VASP_CDTE_DATA_DIR}/{defect}/Groundstate")
        assert isinstance(result.exception, FileNotFoundError)
        assert (
            "The structure file Fake_structure is not present in the directory"
            f" {self.VASP_CDTE_DATA_DIR}/{defect}/Bond_Distortion_-55.0%" in str(result.exception)
        )

        # test running within a single defect directory and specifying no arguments
        os.chdir(f"{self.VASP_CDTE_DATA_DIR}/{defect}")  # vac_1_Cd_0
        result, _, _, _ = self._run_cli(["groundstate"])
        assert os.path.exists("Groundstate/POSCAR")
        assert (
            f"{defect}: Ground state structure (found with -0.55 distortion) saved to "
            f"{os.path.dirname(os.getcwd())}/{defect}/Groundstate/POSCAR" in result.output
        )
        gs_structure = Structure.from_file(f"{self.VASP_CDTE_DATA_DIR}/{defect}/Groundstate/POSCAR")
        assert gs_structure == self.V_Cd_minus0pt55_CONTCAR_struc
        if_present_rm(f"{self.VASP_CDTE_DATA_DIR}/{defect}/Groundstate")

        # test error when no defect folders found
        self.tearDown()
        result, _, _, _ = self._run_cli(
            ["groundstate"],  # use cwd which has no defect directories
            catch_exceptions=True,
        )
        assert isinstance(result.exception, FileNotFoundError)
        assert (
            "No folders with valid defect names (should end with charge e.g. 'vac_1_Cd_-2') found in"
            f" output_path: '{os.path.abspath('.')}'. Please check the path and try again."
            in str(result.exception)
        )

        # test "*High_Energy*" ignored and doesn't cause errors
        defect = "vac_1_Cd_0"  # in self.VASP_CDTE_DATA_DIR
        if not os.path.exists(
            os.path.join(self.EXAMPLE_RESULTS, "v_Cd_0/Bond_Distortion_-48.0%_High_Energy")
        ):
            shutil.copytree(
                os.path.join(self.EXAMPLE_RESULTS, "v_Cd_0/Bond_Distortion_-60.0%"),
                os.path.join(
                    self.VASP_CDTE_DATA_DIR,
                    f"{defect}/Bond_Distortion_-48.0%_High_Energy",
                ),
            )
        result, _, _, _ = self._run_cli(
            [
                "groundstate",
                "-p",
                self.VASP_CDTE_DATA_DIR,
            ],
        )
        assert os.path.exists(f"{self.VASP_CDTE_DATA_DIR}/{defect}/Groundstate/POSCAR")
        gs_structure = Structure.from_file(f"{self.VASP_CDTE_DATA_DIR}/{defect}/Groundstate/POSCAR")
        assert gs_structure == self.V_Cd_minus0pt55_CONTCAR_struc
        if_present_rm(f"{self.VASP_CDTE_DATA_DIR}/{defect}/Groundstate")
        assert "High_Energy" not in result.output

        # test energies parsed if no energies file present
        defect = "v_Ti_0"
        os.chdir(f"{self.EXAMPLE_RESULTS}/{defect}")  # run from within defect folder
        result, _, _, _ = self._run_cli(
            [
                "groundstate",
            ],
        )
        assert os.path.exists(f"{self.EXAMPLE_RESULTS}/{defect}/Groundstate/POSCAR")
        assert (
            f"{defect}: Ground state structure (found with -0.4 distortion) saved to"
            f" {self.EXAMPLE_RESULTS}/{defect}/Groundstate/POSCAR" in result.output
        )
        gs_structure = Structure.from_file(f"{self.EXAMPLE_RESULTS}/{defect}/Groundstate/POSCAR")
        V_Ti_minus0pt4_structure = Structure.from_file(
            f"{self.EXAMPLE_RESULTS}/{defect}/Bond_Distortion_-40.0%/CONTCAR"
        )
        assert gs_structure == V_Ti_minus0pt4_structure
        if_present_rm(f"{self.EXAMPLE_RESULTS}/{defect}/Groundstate")
        self.tearDown()  # return to test file directory

        # test non-verbose output
        defect = "vac_1_Cd_0"  # in VASP_CDTE_DATA_DIR
        result, _, _, _ = self._run_cli(
            [
                "groundstate",
                "-p",
                self.VASP_CDTE_DATA_DIR,
                "-nv",
            ],
        )
        assert os.path.exists(f"{self.VASP_CDTE_DATA_DIR}/{defect}/Groundstate/POSCAR")
        assert not result.output  # no output (No "Parsing..." or "Groundstate structure
        # saved to...")
        gs_structure = Structure.from_file(f"{self.VASP_CDTE_DATA_DIR}/{defect}/Groundstate/POSCAR")
        assert gs_structure == self.V_Cd_minus0pt55_CONTCAR_struc
        if_present_rm(f"{self.VASP_CDTE_DATA_DIR}/{defect}/Groundstate")

        # test with a positive charge defect but old naming format
        os.chdir(f"{self.EXAMPLE_RESULTS}")
        os.mkdir("test_groundstate_all")
        os.chdir("test_groundstate_all")
        defect = "v_Ti_1"
        shutil.copytree("../v_Ti_0", defect)
        result, _, _, _ = self._run_cli(
            [
                "groundstate",
            ],
        )
        assert os.path.exists(f"{defect}/Groundstate/POSCAR")
        assert (
            f"{defect}: Ground state structure (found with -0.4 distortion) saved to"
            f" ./{defect}/Groundstate/POSCAR" in result.output
        )
        gs_structure = Structure.from_file(f"{defect}/Groundstate/POSCAR")
        V_Ti_minus0pt4_structure = Structure.from_file(f"{defect}/Bond_Distortion_-40.0%/CONTCAR")
        assert gs_structure == V_Ti_minus0pt4_structure

        # test groundstate with only Unperturbed not high energy (should still write groundstate fine)
        os.chdir(f"{self.EXAMPLE_RESULTS}")
        os.mkdir("test_groundstate_only_unp")
        os.chdir("test_groundstate_only_unp")
        defect = "v_Ti_0"
        shutil.copytree("../v_Ti_0", defect)
        os.chdir("v_Ti_0")
        os.remove("Bond_Distortion_-40.0%/OUTCAR")
        os.remove("Unperturbed/OUTCAR")
        dumpfn({"distortions": {}, "Unperturbed": -822.66563022}, "v_Ti_0.yaml")  # only Unperturbed
        # parsed as all high energy

        result, _, _, _ = self._run_cli(
            [
                "groundstate",
            ],
        )
        assert os.path.exists("Groundstate/POSCAR")
        gs_structure = Structure.from_file("Groundstate/POSCAR")
        V_Ti_minus0pt4_structure = Structure.from_file("Unperturbed/CONTCAR")
        assert gs_structure == V_Ti_minus0pt4_structure
        self.tearDown()  # return to test file directory

    def test_mag(self):
        """Test the snb-mag command."""
        result, _, _, _ = self._run_cli(
            ["mag", "-v", "-o", f"{self.EXAMPLE_RESULTS}/v_Ti_0/Unperturbed/OUTCAR"],
        )
        assert "Magnetisation is above threshold (>0.01 mu_B/atom)" in result.output
        assert result.exit_code == 1

        # test defaulting to current OUTCAR:
        os.chdir(f"{self.EXAMPLE_RESULTS}/v_Ti_0/Unperturbed")
        result, _, _, _ = self._run_cli(["mag", "-v"])
        assert "Magnetisation is above threshold (>0.01 mu_B/atom)" in result.output
        assert result.exit_code == 1

        # test quiet output when no args set (no help message printed!)
        result, _, _, _ = self._run_cli(["mag"])
        assert not result.output
        assert result.exit_code == 1

        # test ISPIN =2 OUTCAR with mag below threshold
        with open("INCAR", "w") as f:
            f.write("ISPIN = 2")
        result, _, _, _ = self._run_cli(["mag", "-v", "-t", "1"])
        assert "Magnetisation is below threshold (<1.0 mu_B/atom)" in result.output
        assert result.exit_code == 0

    def test_verbose_output_non_utf8_stdout(self):
        """
        Test that verbose ``snb-generate`` (incl. dimer info) and ``snb-mag`` output does not crash
        with a non-UTF-8 stdout (e.g. redirected output on Windows, or a non-UTF-8 locale).
        """
        for charset in ["cp1252", "cp932"]:  # stdout encoding, e.g. Western European / Japanese Windows
            os.chdir(os.path.dirname(__file__))
            runner = CliRunner(charset=charset)
            result = runner.invoke(
                snb,
                [
                    "generate",
                    "-d",
                    f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                    "-b",
                    f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                    "-c 0",
                    "-v",
                ],
                catch_exceptions=False,
            )
            assert result.exit_code == 0
            assert "will rattle with a std dev of 0.28 Angstrom" in result.output
            assert "Distorted Neighbour Distances: 2.76 Angstrom" in result.output  # dimer info
            self.tearDown()

            os.chdir(f"{self.EXAMPLE_RESULTS}/v_Ti_0/Unperturbed")
            with open("INCAR", "w") as f:
                f.write("ISPIN = 2")
            result = runner.invoke(snb, ["mag", "-v", "-t", "1"])
            if_present_rm("INCAR")
            assert "Magnetisation is below threshold (<1.0 mu_B/atom)" in result.output
            assert result.exit_code == 0

    def test_generate_ase(self):
        """Test snb-generate with --code ase (writes input_structure.xyz only)."""
        result, _, _, _ = self._run_cli(
            [
                "generate",
                "-d",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_V_Cd_POSCAR",
                "-b",
                f"{self.VASP_CDTE_DATA_DIR}/CdTe_Bulk_Supercell_POSCAR",
                "-c",
                "0",
                "--code",
                "ase",
            ],
        )
        assert result.exit_code == 0
        dist_folder = "v_Cd_Td_Te2.83_0/Bond_Distortion_-30.0%"
        # Only the ASE input structure is written (no VASP files)
        assert os.listdir(dist_folder) == ["input_structure.xyz"]
        atoms = ase.io.read(f"{dist_folder}/input_structure.xyz")
        assert atoms.info == {  # even electron count: singlet
            "charge": 0,
            "distortion": "Bond_Distortion_-30.0%",
            "spin": 1,
        }
        assert "oxi_states" not in atoms.arrays

    def test_analyse_ase(self):
        """Test snb-analyse with --code ase (structures read from ase_relaxed.xyz)."""
        setup_ase_defect_dirs(self.ASE_TEST_DIR, self.ase_energies)
        result, _, _, _ = self._run_cli(
            ["analyse", "-p", self.ASE_TEST_DIR, "-d", "v_Cd_0", "--code", "ase"]
        )
        assert result.exit_code == 0

        dataframe = pd.read_csv(f"{self.ASE_TEST_DIR}/v_Cd_0/v_Cd_0.csv")
        assert len(dataframe) == 5  # 4 distortions and Unperturbed
        # Displacements calculated for every structure (none stored as "Not converged")
        displacement_column = next(column for column in dataframe.columns if "Displacements" in column)
        assert dataframe[displacement_column].notna().all()

    def test_regenerate_ase(self):
        """Test snb-regenerate with --code ase and no --filename (default ase_relaxed.xyz used)."""
        setup_ase_defect_dirs(self.ASE_TEST_DIR, self.ase_energies)
        result, _, _, _ = self._run_cli(["regenerate", "-p", self.ASE_TEST_DIR, "--code", "ase"])
        assert result.exit_code == 0

        # v_Cd_0 energy-lowering distortion written for v_Cd_+1, with its own charge and spin
        new_input = f"{self.ASE_TEST_DIR}/v_Cd_+1/Bond_Distortion_-10.0%_from_0/input_structure.xyz"
        assert ase.io.read(new_input).info == {
            "charge": 1,
            "distortion": "Bond_Distortion_-10.0%_from_0",
            "spin": 2,
        }
        assert not os.path.exists(f"{self.ASE_TEST_DIR}/v_Cd_0/Bond_Distortion_-10.0%_from_+1")

    def test_groundstate_ase(self):
        """Test snb-groundstate with --code ase, from the top-level and within a defect folder."""
        setup_ase_defect_dirs(self.ASE_TEST_DIR, self.ase_energies)
        ase_args = ["--code", "ase", "-sf", "ase_relaxed.xyz", "-gsf", "input_structure.xyz"]
        groundstate_file = f"{self.ASE_TEST_DIR}/v_Cd_0/Groundstate/input_structure.xyz"

        # Test running from the top-level directory: lowest-energy ase_relaxed.xyz (-10%) copied
        result, _, _, _ = self._run_cli(["groundstate", "-p", self.ASE_TEST_DIR, *ase_args])
        assert result.exit_code == 0
        assert np.isclose(ase.io.read(groundstate_file).get_potential_energy(), -101.0)
        shutil.rmtree(f"{self.ASE_TEST_DIR}/v_Cd_0/Groundstate")

        # Test running within the defect folder
        os.chdir(f"{self.ASE_TEST_DIR}/v_Cd_0")
        result, _, _, _ = self._run_cli(["groundstate", *ase_args])
        os.chdir(file_path)
        assert result.exit_code == 0
        assert np.isclose(ase.io.read(groundstate_file).get_potential_energy(), -101.0)

    @patch("shakenbreak.mlip._load_mlip_calculator")
    def test_run_ase(self, mock_load_calculator):
        """
        Test snb-run-ase from the top-level, a defect and a distortion folder, and with no distortion
        folders. A Lennard-Jones calculator is used in place of the MLIP, so no MLIP package is needed.
        """
        mock_load_calculator.return_value = lj_calculator()
        ase_cdte_dir = os.path.join(self.DATA_DIR, "ase", "CdTe")  # input_structure.xyz files only
        # Only a few steps, as convergence isn't checked here
        model_args = ["--mlip", "mace", "--model", "some/dir/foo.model", "--steps", "2"]

        # Test running from the top-level directory: all 10 distortion folders relaxed
        shutil.copytree(ase_cdte_dir, self.ASE_TEST_DIR)
        os.chdir(self.ASE_TEST_DIR)
        result, _, _, _ = self._run_cli(["run_ase", *model_args])
        os.chdir(file_path)
        assert result.exit_code == 0
        mock_load_calculator.assert_called_with("mace", "some/dir/foo.model", device="cpu", head=None)
        relaxed_files = glob.glob(f"{self.ASE_TEST_DIR}/**/ase_relaxed.xyz", recursive=True)
        assert len(relaxed_files) == 10
        # Model label: MLIP and model file name (without its directory)
        for file in relaxed_files:
            assert ase.io.read(file).info["calc_label"] == "mace:foo.model"
        shutil.rmtree(self.ASE_TEST_DIR)

        # Test running within a defect folder: only its 5 distortion folders relaxed
        shutil.copytree(ase_cdte_dir, self.ASE_TEST_DIR)
        os.chdir(f"{self.ASE_TEST_DIR}/v_Cd_0")
        result, _, _, _ = self._run_cli(["run_ase", *model_args])
        os.chdir(file_path)
        assert result.exit_code == 0
        relaxed_files = glob.glob(f"{self.ASE_TEST_DIR}/**/ase_relaxed.xyz", recursive=True)
        assert len(relaxed_files) == 5
        assert all(
            file.startswith(os.path.join(self.ASE_TEST_DIR, "v_Cd_0", "")) for file in relaxed_files
        )
        shutil.rmtree(self.ASE_TEST_DIR)

        # Test running within a distortion folder, with --head: only that folder relaxed, and the
        # head added to the model label
        shutil.copytree(ase_cdte_dir, self.ASE_TEST_DIR)
        os.chdir(f"{self.ASE_TEST_DIR}/v_Cd_0/Dimer")
        result, _, _, _ = self._run_cli(["run_ase", *model_args, "--head", "omat_pbe"])
        os.chdir(file_path)
        assert result.exit_code == 0
        mock_load_calculator.assert_called_with(
            "mace", "some/dir/foo.model", device="cpu", head="omat_pbe"
        )
        relaxed_files = glob.glob(f"{self.ASE_TEST_DIR}/**/ase_relaxed.xyz", recursive=True)
        assert relaxed_files == [os.path.join(self.ASE_TEST_DIR, "v_Cd_0", "Dimer", "ase_relaxed.xyz")]
        assert ase.io.read(relaxed_files[0]).info["calc_label"] == "mace:foo.model:omat_pbe"
        shutil.rmtree(self.ASE_TEST_DIR)

        # Test warning when there are no distortion folders: nothing run
        os.mkdir(self.ASE_TEST_DIR)
        os.chdir(self.ASE_TEST_DIR)
        with warnings.catch_warnings():  # show the warning even if raised by an earlier test
            warnings.simplefilter("always")
            result, _, _, w = self._run_cli(["run_ase", *model_args])
        os.chdir(file_path)
        assert result.exit_code == 0
        assert any("No distortion folders containing" in str(warning.message) for warning in w)
        assert os.listdir(self.ASE_TEST_DIR) == []
