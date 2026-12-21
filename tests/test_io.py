"""Tests for the ``shakenbreak.io`` module."""

import os
import shutil
import tempfile
import unittest
import warnings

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
            "ELECTRONS": {"conv_thr": "1d-7"},
            "ATOMIC_SPECIES": {"Si": "1.00 Si.vbc"},
        }
        assert test_params == params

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

            # No energy in the file: skipped, instead of raising an error
            relaxed_file = os.path.join(defect_dir, "Bond_Distortion_10.0%", "ase_relaxed.xyz")
            atoms = ase.io.read(relaxed_file)
            atoms.calc = None
            ase.io.write(relaxed_file, atoms, format="extxyz")

            stdout = std_io.StringIO()
            with contextlib.redirect_stdout(stdout):
                parse_energies("v_Cd_0", tmp_dir, code="ase")

            assert "Dimer for v_Cd_0 is not fully relaxed" in stdout.getvalue()
            assert "Bond_Distortion_0.0% for v_Cd_0 is not fully relaxed" not in stdout.getvalue()
            assert loadfn(os.path.join(defect_dir, "v_Cd_0.yaml")) == {
                "distortions": {-0.1: -101.0, 0.0: -100.2, "Dimer": -100.3},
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
