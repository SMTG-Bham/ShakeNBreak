"""Tests for the ``shakenbreak.io`` module."""

import gzip
import os
import shutil
import tempfile
import unittest
import warnings
from unittest.mock import patch

import pytest

# use doped efficiency functions for speed (speeds up structure matching dramatically):
from doped.utils.efficiency import Composition as doped_Composition
from doped.utils.efficiency import IStructure as doped_IStructure
from doped.utils.efficiency import PeriodicSite as doped_PeriodicSite
from monty.serialization import loadfn
from pymatgen.core.structure import Composition, IStructure, PeriodicSite, Structure

from shakenbreak.analysis import _cached_calculate_atomic_disp
from shakenbreak.io import (
    parse_energies,
    parse_fhi_aims_input,
    parse_qe_input,
    parse_structure,
    read_structure_w_ase,
    read_vasp_structure,
)

Composition.__instances__ = {}
Composition.__eq__ = doped_Composition.__eq__
PeriodicSite.__eq__ = doped_PeriodicSite.__eq__
PeriodicSite.__hash__ = doped_PeriodicSite.__hash__
IStructure.__instances__ = {}
IStructure.__eq__ = doped_IStructure.__eq__


class IoTestCase(unittest.TestCase):
    """Test functions in shakenbreak.io.
    Note that io.parse_energies is tested via test_cli.py.
    """

    def setUp(self):
        self.DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
        self.VASP_CDTE_DATA_DIR = os.path.join(self.DATA_DIR, "vasp/CdTe")

    def test_read_vasp_structure(self):
        """Test read_vasp_structure() function."""
        with warnings.catch_warnings(record=True) as w:
            output = read_vasp_structure("fake_file")
            warning_message = (
                "fake_file file doesn't exist, storing as 'Not converged'. Check path & relaxation"
            )
            user_warnings = [warning for warning in w if warning.category is UserWarning]
            assert len(user_warnings) == 1
            assert warning_message in str(user_warnings[0].message)
            assert output == "Not converged"

        with warnings.catch_warnings(record=True) as w:
            output = read_vasp_structure(
                os.path.join(self.VASP_CDTE_DATA_DIR, "CdTe_sub_1_In_on_Cd_1.yaml")
            )
            warning_message = (
                "Problem parsing structure from "
                f"{os.path.join(self.VASP_CDTE_DATA_DIR, 'CdTe_sub_1_In_on_Cd_1.yaml')}; "
                "KeyError('lattice'). Storing as 'Not converged'. Check file & relaxation."
            ).replace(
                "\\", "/"
            )  # read_vasp_structure() normalises to forward slashes
            user_warnings = [warning for warning in w if warning.category is UserWarning]
            assert len(user_warnings) == 1
            assert warning_message in str(user_warnings[0].message)
            assert output == "Not converged"

        with warnings.catch_warnings(record=True) as w:
            output = read_vasp_structure(os.path.join(self.VASP_CDTE_DATA_DIR, "CdTe_V_Cd_POSCAR"))
            V_Cd_struc = Structure.from_file(os.path.join(self.VASP_CDTE_DATA_DIR, "CdTe_V_Cd_POSCAR"))
            user_warnings = [warning for warning in w if warning.category is UserWarning]
            assert len(user_warnings) == 0
            assert output == V_Cd_struc

    def test_read_espresso_structure(self):
        """Test reading of Quantum Espresso structure outputs."""
        structure_from_cif = Structure.from_file(
            os.path.join(self.DATA_DIR, "quantum_espresso/espresso_structure.cif")
        )
        structure_from_espresso_output = read_structure_w_ase(
            os.path.join(
                self.DATA_DIR,
                "quantum_espresso/vac_1_Cd_0/Bond_Distortion_30.0%/espresso.out",
            )
        )
        assert _cached_calculate_atomic_disp(structure_from_cif, structure_from_espresso_output)[0] < 0.01

    def test_read_cp2k_structure(self):
        """Test reading of CP2k structure outputs."""
        path = os.path.join(self.DATA_DIR, "cp2k/cp2k.restart")
        structure = read_structure_w_ase(path)
        test_structure = Structure.from_file(os.path.join(self.DATA_DIR, "cp2k/POSCAR"))
        assert test_structure == structure

    def test_read_castep_structure(self):
        """Test reading of CASTEP structure outputs."""
        path = os.path.join(self.DATA_DIR, "castep/Si2-cellopt-aniso.castep")
        structure = read_structure_w_ase(path)
        test_structure = Structure.from_file(os.path.join(self.DATA_DIR, "castep/POSCAR"))
        assert _cached_calculate_atomic_disp(test_structure, structure)[0] < 0.01
        # CASTEP warnings in the file aren't raised, as ``snb-regenerate`` skips structures with warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            read_structure_w_ase(
                os.path.join(self.DATA_DIR, "castep/vac_1_Cd_0/Bond_Distortion_30.0%/geom.castep")
            )
        assert not [warning for warning in w if warning.category is UserWarning]

    def test_read_fhi_aims_structure(self):
        """Test reading of FHI-aims structure outputs."""
        path = os.path.join(self.DATA_DIR, "fhi_aims/Si_opt.out")
        structure = read_structure_w_ase(path)
        test_structure = Structure.from_file(os.path.join(self.DATA_DIR, "fhi_aims/POSCAR"))
        assert _cached_calculate_atomic_disp(test_structure, structure)[0] < 0.01
        # Test parsing geometry.in file
        path = os.path.join(self.DATA_DIR, "fhi_aims/geometry.in")
        structure = read_structure_w_ase(path)
        test_structure = Structure.from_file(os.path.join(self.DATA_DIR, "fhi_aims/POSCAR_geom"))
        assert _cached_calculate_atomic_disp(test_structure, structure)[0] < 0.01
        # Test default structure file
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copyfile(path, f"{tmp}/geometry.in.next_step")
            assert parse_structure("fhi-aims", tmp) == structure

    def test_parse_qe_input(self):
        """Test parse_qe_input() function."""
        path = os.path.join(self.DATA_DIR, "quantum_espresso/qe.in")
        params = parse_qe_input(path)
        test_params = {
            "CONTROL": {
                "title": "Si bulk",
                "calculation": "relax",
                "restart_mode": "from_scratch",
                "outdir": "Si_example/",
                "pseudo_dir": "/home/ireaml/pw/pseudo/",
            },
            "SYSTEM": {"ecutwfc": 18.0, "ecutrho": 72.0},
            "ELECTRONS": {"conv_thr": 1e-7},
        }
        assert test_params == params

    def test_parse_qe_input_quoted_strings(self):
        """Test parse_qe_input() with quoted strings, comments, logicals and other valid QE syntax."""
        path = os.path.join(self.DATA_DIR, "quantum_espresso/qe_quoted.in")
        params = parse_qe_input(path)
        test_params = {
            "CONTROL": {
                "title": "Si bulk",
                "calculation": "relax",
                "restart_mode": "from_scratch",
                "outdir": "Si_example/",
                "pseudo_dir": "/home/user/pw/pseudo=new/",
                "tprnfor": True,
            },
            "SYSTEM": {"ecutwfc": 18.0, "ecutrho": 72.0, "nspin": 2, "occupations": "smearing"},
            "ELECTRONS": {"conv_thr": 1e-7},
        }
        assert test_params == params
        assert isinstance(params["SYSTEM"]["nspin"], int)  # "2.0" is not a valid integer for QE

    def test_parse_qe_input_unquoted_path(self):
        """Test parse_qe_input() raises an informative error for (invalid) unquoted paths."""
        with tempfile.TemporaryDirectory() as tmp:
            with open(f"{tmp}/qe.in", "w", encoding="utf-8") as f:
                f.write("&CONTROL\n outdir = ./tmp/\n calculation = 'relax'\n/\n")
            with pytest.raises(ValueError, match="must be enclosed in quotes"):
                parse_qe_input(f"{tmp}/qe.in")

    def test_parse_fhi_aims_input(self):
        """Test parse_fhi_aims_input() function."""
        path = os.path.join(self.DATA_DIR, "fhi_aims/control.in")
        params = parse_fhi_aims_input(path)
        test_params = {
            "xc": "pbe",
            "charge": 0.0,
            "spin": "collinear",
            "default_initial_moment": 0.0,
            "sc_iter_limit": 100.0,
            "relax_geometry": ["bfgs", 0.001],
        }
        assert test_params == params

    def test_parse_input_bom_and_locale_encoding(self):
        """Test parsing QE/FHI-aims input files with a BOM, or in a non-UTF-8 locale encoding."""
        for parse_func, path in [
            (parse_qe_input, os.path.join(self.DATA_DIR, "quantum_espresso/qe.in")),
            (parse_fhi_aims_input, os.path.join(self.DATA_DIR, "fhi_aims/control.in")),
        ]:
            with open(path, encoding="utf-8") as f:
                contents = f.read()
            with tempfile.TemporaryDirectory() as tmp:
                with open(f"{tmp}/bom.in", "w", encoding="utf-8-sig") as f:  # BOM before first keyword
                    f.write("".join(line for line in contents.splitlines(True) if line[0] != "#").lstrip())
                assert parse_func(f"{tmp}/bom.in") == parse_func(path)

                with open(f"{tmp}/latin1.in", "w", encoding="latin-1") as f:  # e.g. Windows-written file
                    f.write(f"# Bond lengths in \u00c5\n{contents}")
                with (  # locale encoding, also in UTF-8 mode (PYTHONUTF8=1; default from Python 3.15)
                    patch("locale.getencoding", return_value="latin-1", create=True),  # Python >= 3.11
                    patch("locale.getpreferredencoding", return_value="utf-8"),  # UTF-8 mode
                ):
                    assert parse_func(f"{tmp}/latin1.in") == parse_func(path)

    def test_parse_energies_ase(self):
        """Test parse_energies() with code="ase", reading the ase_relaxed.xyz outputs."""
        import contextlib
        import io as std_io
        import tempfile

        import ase.io
        from test_cli import setup_ase_defect_dirs

        # Energies (eV) of the fake ase_relaxed.xyz outputs.
        energies = {
            "v_Cd_0": {
                "Unperturbed": -100.0,
                "Bond_Distortion_-10.0%": -101.0,
                "Bond_Distortion_0.0%": -100.2,
                "Bond_Distortion_10.0%": -100.1,
                "Dimer": -100.3,
            },
            "v_Cd_+1": {"Unperturbed": -100.0},
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            setup_ase_defect_dirs(tmp_dir, energies)
            defect_dir = os.path.join(tmp_dir, "v_Cd_0")

            # No converged flag: assumed converged
            relaxed_file = os.path.join(defect_dir, "Bond_Distortion_0.0%", "ase_relaxed.xyz")
            atoms = ase.io.read(relaxed_file)
            atoms.info.pop("converged")
            ase.io.write(relaxed_file, atoms, format="extxyz")

            # converged=False: still parsed, but reported as not fully relaxed
            relaxed_file = os.path.join(defect_dir, "Dimer", "ase_relaxed.xyz")
            atoms = ase.io.read(relaxed_file)
            atoms.info["converged"] = False
            ase.io.write(relaxed_file, atoms, format="extxyz")

            stdout = std_io.StringIO()
            with contextlib.redirect_stdout(stdout):
                parse_energies("v_Cd_0", tmp_dir, code="ase")

            assert "Dimer for v_Cd_0 is not fully relaxed" in stdout.getvalue()
            assert "Bond_Distortion_0.0% for v_Cd_0 is not fully relaxed" not in stdout.getvalue()
            assert loadfn(os.path.join(defect_dir, "v_Cd_0.yaml")) == {
                "distortions": {-0.1: -101.0, 0.0: -100.2, 0.1: -100.1, "Dimer": -100.3},
                "Unperturbed": -100.0,
            }

    def test_parse_energies_ase_unreadable_files(self):
        """Test that ase_relaxed.xyz files without a readable energy are skipped with a warning."""
        import ase.io
        from test_cli import setup_ase_defect_dirs

        energies = {
            "v_Cd_0": {
                "Unperturbed": -100.0,
                "Bond_Distortion_-10.0%": -101.0,
                "Bond_Distortion_0.0%": -100.2,
                "Bond_Distortion_10.0%": -100.1,
                "Dimer": -100.3,
            },
            "v_Cd_+1": {"Unperturbed": -100.0},
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            setup_ase_defect_dirs(tmp_dir, energies)
            defect_dir = f"{tmp_dir}/v_Cd_0"
            no_energy_file = os.path.join(defect_dir, "Bond_Distortion_0.0%", "ase_relaxed.xyz")
            empty_file = os.path.join(defect_dir, "Bond_Distortion_10.0%", "ase_relaxed.xyz")
            truncated_file = os.path.join(defect_dir, "Dimer", "ase_relaxed.xyz")

            # Structure without an energy
            atoms = ase.io.read(no_energy_file)
            atoms.calc = None  # Delete energy from file
            ase.io.write(no_energy_file, atoms, format="extxyz")

            # Empty file
            open(empty_file, "w").close()

            # File cut off partway through the list of atoms
            os.truncate(truncated_file, os.path.getsize(truncated_file) // 2)

            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                parse_energies("v_Cd_0", tmp_dir, code="ase")

            messages = [str(warning.message) for warning in w]
            for file in [no_energy_file, empty_file, truncated_file]:
                assert any(f"No energy found in {file}" in message for message in messages)

            # The other distortions are still parsed
            assert loadfn(os.path.join(defect_dir, "v_Cd_0.yaml")) == {
                "distortions": {-0.1: -101.0},
                "Unperturbed": -100.0,
            }

    def test_parse_energies_output_filename(self):
        """Test ``parse_energies`` using ``filename`` when the default output file is absent."""
        for code, subdir, default_output in [
            ("espresso", "quantum_espresso", "espresso.out"),
            ("cp2k", "cp2k", "relax.out"),
            ("fhi-aims", "fhi_aims", "aims.out"),
        ]:
            with tempfile.TemporaryDirectory() as tmp:
                shutil.copytree(f"{self.DATA_DIR}/{subdir}/vac_1_Cd_0", f"{tmp}/vac_1_Cd_0")
                dist_dir = f"{tmp}/vac_1_Cd_0/Bond_Distortion_30.0%"
                os.rename(f"{dist_dir}/{default_output}", f"{dist_dir}/custom.out")
                energies_file = parse_energies("vac_1_Cd_0", tmp, code=code, filename="custom.out")
                assert loadfn(energies_file) == loadfn(f"{tmp}/vac_1_Cd_0/test_vac_1_Cd_0.yaml")

        with tempfile.TemporaryDirectory() as tmp:  # VASP
            shutil.copytree(f"{self.DATA_DIR}/example_results/v_Ti_0", f"{tmp}/v_Ti_0")
            ref_energies = loadfn(parse_energies("v_Ti_0", tmp))
            assert -0.4 in ref_energies["distortions"]
            os.remove(f"{tmp}/v_Ti_0/v_Ti_0.yaml")
            dist_dir = f"{tmp}/v_Ti_0/Bond_Distortion_-40.0%"
            os.rename(f"{dist_dir}/OUTCAR", f"{dist_dir}/OUTCAR_custom")
            assert loadfn(parse_energies("v_Ti_0", tmp, filename="OUTCAR_custom")) == ref_energies

    def test_parse_energies_output_without_energy(self):
        """
        Test ``parse_energies`` when an output file has no energy yet (e.g. job
        only just started), and that ``.castep_bin`` files are not parsed as
        CASTEP output.
        """
        for code, subdir, output, new_output in [
            ("cp2k", "cp2k", "relax.out", "relax.out"),
            ("castep", "castep", "geom.castep", "geom.castep"),
            ("castep", "castep", "geom.castep", "geom.castep_bin"),
        ]:
            with tempfile.TemporaryDirectory() as tmp:
                shutil.copytree(f"{self.DATA_DIR}/{subdir}/vac_1_Cd_0", f"{tmp}/vac_1_Cd_0")
                with open(f"{tmp}/vac_1_Cd_0/Bond_Distortion_30.0%/{output}") as f:
                    lines = f.readlines()
                os.mkdir(f"{tmp}/vac_1_Cd_0/Bond_Distortion_-30.0%")
                with open(f"{tmp}/vac_1_Cd_0/Bond_Distortion_-30.0%/{new_output}", "w") as f:
                    # header only (before any energy line) for output file, all lines for castep_bin:
                    f.writelines(lines if new_output.endswith("_bin") else lines[:100])

                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    energies_file = parse_energies("vac_1_Cd_0", tmp, code=code)
                assert loadfn(energies_file) == loadfn(f"{tmp}/vac_1_Cd_0/test_vac_1_Cd_0.yaml")
                expected_warning = (
                    "No output file in Bond_Distortion_-30.0% directory"
                    if new_output.endswith("_bin")
                    else f"No energy found in {tmp}/vac_1_Cd_0/Bond_Distortion_-30.0%/{new_output}"
                )
                assert any(  # "/" separators, as the CP2K output path is joined with ``os.path.join``
                    expected_warning.replace("\\", "/") in str(warning.message).replace("\\", "/")
                    for warning in w
                )

    def test_parse_castep_energies(self):
        """
        Test ``parse_energies`` with CASTEP DMD and BFGS (with smearing) outputs, energies with exponents,
        SEDC (dispersion-corrected) outputs, appended runs and compressed outputs.
        """
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(f"{self.DATA_DIR}/castep/vac_1_Cd_0", f"{tmp}/vac_1_Cd_0")  # DMD
            with open(f"{tmp}/vac_1_Cd_0/Bond_Distortion_30.0%/geom.castep") as f:
                dmd_castep = f.read()
            with open(f"{self.DATA_DIR}/castep/Si2-cellopt-aniso.castep") as f:
                bfgs_castep = f.read()  # BFGS, with smearing
            for path, castep_output in {
                "Bond_Distortion_-30.0%/Si2-cellopt-aniso.castep": bfgs_castep,
                "Rattled/geom.castep": "Final energy =  -2.29373775E+003     eV\n",
                "Bond_Distortion_-10.0%/geom.castep": bfgs_castep + dmd_castep,  # appended re-run
                "Bond_Distortion_-20.0%/geom.castep": (  # SEDC, no smearing
                    "Final energy =  -340.9491006696     eV\n"
                    "Dispersion corrected final energy* =  -341.5163888035     eV\n"
                ),
                "Bond_Distortion_20.0%/geom.castep": (  # SEDC, with smearing
                    "Final energy, E             =  -340.9490879813     eV\n"
                    "Final free energy (E-TS)    =  -340.9490902954     eV\n"
                    "NB est. 0K energy (E-0.5TS)      =  -340.9490891384     eV\n"
                    "Dispersion corrected final energy*, Ecor          =  -341.5163768370     eV\n"
                    "Dispersion corrected final free energy* (Ecor-TS) =  -341.5163791511     eV\n"
                    "NB dispersion corrected est. 0K energy* (Ecor-0.5TS) =  -341.5163779940     eV\n"
                ),
            }.items():
                os.mkdir(f"{tmp}/vac_1_Cd_0/{os.path.dirname(path)}")
                with open(f"{tmp}/vac_1_Cd_0/{path}", "w") as f:
                    f.write(castep_output)
            os.mkdir(f"{tmp}/vac_1_Cd_0/Bond_Distortion_10.0%")
            with gzip.open(f"{tmp}/vac_1_Cd_0/Bond_Distortion_10.0%/geom.castep.gz", "wt") as f:
                f.write(bfgs_castep)
            os.mkdir(f"{tmp}/vac_1_Cd_0/Bond_Distortion_40.0%")  # uncompressed preferred over (old) .gz
            with gzip.open(f"{tmp}/vac_1_Cd_0/Bond_Distortion_40.0%/geom.castep.gz", "wt") as f:
                f.write(bfgs_castep)
            with open(f"{tmp}/vac_1_Cd_0/Bond_Distortion_40.0%/geom.castep", "w") as f:
                f.write("Final energy =  -2.29373775E+003     eV\n")
            energies = loadfn(parse_energies("vac_1_Cd_0", tmp, code="castep"))

        # energy of the last SCF: 'Final energy' (DMD, no smearing), 'NB est. 0K energy' (BFGS, smearing),
        # dispersion-corrected if SEDC, and from the latest run for appended runs:
        assert energies == {
            "distortions": {
                0.3: -2293.737752256,
                -0.3: -217.0053176696,
                "Rattled": -2293.73775,
                -0.1: -2293.737752256,
                -0.2: -341.5163888035,
                0.2: -341.516377994,
                0.1: -217.0053176696,
                0.4: -2293.73775,
            }
        }

    def test_parse_energies_paths(self):
        """
        Test ``parse_energies`` with a trailing slash in ``defect``, and with
        ``path`` ending in a folder that contains the defect folder.
        """
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(f"{self.DATA_DIR}/quantum_espresso/vac_1_Cd_0", f"{tmp}/vac_1_Cd_0")
            energies_file = parse_energies("vac_1_Cd_0/", tmp, code="espresso")  # e.g. snb-parse -d X/
            assert energies_file == f"{tmp}/vac_1_Cd_0/vac_1_Cd_0.yaml"
            assert loadfn(energies_file) == loadfn(f"{tmp}/vac_1_Cd_0/test_vac_1_Cd_0.yaml")

        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(
                f"{self.DATA_DIR}/quantum_espresso/vac_1_Cd_0", f"{tmp}/vac_1_Cd_0/vac_1_Cd_0"
            )  # e.g. snb-parse run from within the inner folder
            energies_file = parse_energies("vac_1_Cd_0", f"{tmp}/vac_1_Cd_0", code="espresso")
            assert energies_file == f"{tmp}/vac_1_Cd_0/vac_1_Cd_0/vac_1_Cd_0.yaml"
            assert loadfn(energies_file) == loadfn(f"{tmp}/vac_1_Cd_0/vac_1_Cd_0/test_vac_1_Cd_0.yaml")
