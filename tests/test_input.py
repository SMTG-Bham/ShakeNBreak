"""Tests for the ``shakenbreak.input`` module."""

import contextlib
import copy
import datetime as dt
import functools
import locale
import operator
import os
import pathlib
import tempfile
import unittest
import warnings
from unittest.mock import patch

import numpy as np
import pytest
from ase.build import bulk, make_supercell
from ase.io import read
from doped.generation import get_defect_name_from_entry
from doped.vasp import DefectRelaxSet, _test_potcar_functional_choice
from monty.serialization import dumpfn, loadfn
from pymatgen.analysis.defects.generators import VacancyGenerator
from pymatgen.analysis.defects.thermo import DefectEntry
from pymatgen.core.entries import ComputedStructureEntry
from pymatgen.core.periodic_table import DummySpecies, Species
from pymatgen.core.structure import PeriodicSite, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Incar, Kpoints, Poscar, Potcar, UnknownPotcarWarning
from test_cli import if_present_rm

from shakenbreak import input
from shakenbreak.analysis import get_homoionic_bonds
from shakenbreak.distortions import apply_dimer_distortion, distort, rattle
from shakenbreak.energy_lowering_distortions import _copy_espresso_files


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


def _update_struct_defect_dict(defect_dict: dict, structure: Structure, poscar_comment: str) -> dict:
    """
    Given a Structure object and POSCAR comment, update the single defect dictionary (as in the
    ``distorted_defect_dict`` generated in ``Distortions.write_vasp_files()``) with the given values.

    Args:
        defect_dict (:obj:`dict`):
            Dictionary with defect information, as generated in ``Distortions.write_vasp_files()``
        structure (:obj:`~pymatgen.core.structure.Structure`):
            Defect structure as a pymatgen object
        poscar_comment (:obj:`str`):
            Comment to include in the top line of the POSCAR file
    Returns:
        single defect dict, in the ``distorted_defect_dict`` format of ``_create_vasp_input()``.
    """
    defect_dict_copy = copy.deepcopy(defect_dict)
    defect_dict_copy["Defect Structure"] = structure
    defect_dict_copy["POSCAR Comment"] = poscar_comment
    return defect_dict_copy


_DUMMY_SPECIES = DummySpecies("X")


def _get_defect_entry_from_defect(  # from example notebook
    defect,
    defect_supercell,
    charge_state,
    dummy_species=_DUMMY_SPECIES,
):
    """Generate DefectEntry object from Defect object.
    This is used to describe a Defect using a certain simulation cell.
    """
    # Dummy species (used to keep track of the defect coords in the supercell)
    # Find its fractional coordinates & remove it from supercell
    dummy_site = next(
        site for site in defect_supercell if site.species.elements[0].symbol == dummy_species.symbol
    )
    sc_defect_frac_coords = dummy_site.frac_coords
    defect_supercell.remove(dummy_site)

    computed_structure_entry = ComputedStructureEntry(
        structure=defect_supercell,
        energy=0.0,  # needs to be set, so set to 0.0
    )
    return DefectEntry(
        defect=defect,
        charge_state=charge_state,
        sc_entry=computed_structure_entry,
        sc_defect_frac_coords=sc_defect_frac_coords,
    )


class InputTestCase(unittest.TestCase):
    """Test ShakeNBreak structure distortion helper functions."""

    def setUp(self):
        warnings.filterwarnings("ignore", category=UnknownPotcarWarning)

    @classmethod
    def setUpClass(cls):
        cls.DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
        cls.VASP_DIR = os.path.join(cls.DATA_DIR, "vasp")
        cls.VASP_CDTE_DATA_DIR = os.path.join(cls.DATA_DIR, "vasp/CdTe")
        cls.CASTEP_DATA_DIR = os.path.join(cls.DATA_DIR, "castep")
        cls.CP2K_DATA_DIR = os.path.join(cls.DATA_DIR, "cp2k")
        cls.FHI_AIMS_DATA_DIR = os.path.join(cls.DATA_DIR, "fhi_aims")
        cls.ESPRESSO_DATA_DIR = os.path.join(cls.DATA_DIR, "quantum_espresso")
        cls.ASE_DATA_DIR = os.path.join(cls.DATA_DIR, "ase")
        cls.CdTe_bulk_struc = Structure.from_file(
            os.path.join(cls.VASP_CDTE_DATA_DIR, "CdTe_Bulk_Supercell_POSCAR")
        )

        cls.cdte_doped_defect_dict = loadfn(  # old doped defects dict
            os.path.join(cls.VASP_CDTE_DATA_DIR, "CdTe_defects_dict.json")
        )
        cls.cdte_doped_reduced_defect_gen = loadfn(
            os.path.join(cls.VASP_CDTE_DATA_DIR, "reduced_CdTe_defect_gen.json")
        )
        cls.cdte_defects = {}
        # Refactor to dict of DefectEntrys objects, with doped/PyCDT names
        for defects_type, defect_dict_list in cls.cdte_doped_defect_dict.items():
            if "bulk" not in defects_type:
                for defect_dict in defect_dict_list:
                    cls.cdte_defects[defect_dict["name"]] = [
                        input._get_defect_entry_from_defect(
                            defect=input.generate_defect_object(
                                single_defect_dict=defect_dict,
                                bulk_dict=cls.cdte_doped_defect_dict["bulk"],
                            ),
                            charge_state=charge,
                        )
                        for charge in defect_dict["charges"]
                    ]

        cls.cdte_doped_extrinsic_defects_dict = loadfn(
            os.path.join(cls.VASP_CDTE_DATA_DIR, "CdTe_extrinsic_defects_dict.json")
        )
        # Refactor to dict of DefectEntrys objects, with doped/PyCDT names
        cls.cdte_extrinsic_defects = {}
        for (
            defects_type,
            defect_dict_list,
        ) in cls.cdte_doped_extrinsic_defects_dict.items():
            if "bulk" not in defects_type:
                for defect_dict in defect_dict_list:
                    cls.cdte_extrinsic_defects[defect_dict["name"]] = [
                        input._get_defect_entry_from_defect(
                            defect=input.generate_defect_object(
                                single_defect_dict=defect_dict,
                                bulk_dict=cls.cdte_doped_defect_dict["bulk"],
                            ),
                            charge_state=charge,
                        )
                        for charge in defect_dict["charges"]
                    ]

        # Refactor doped defect dict to list of list of DefectEntrys() objects
        # (there's a DefectEntry for each charge state)
        cls.cdte_defect_list = functools.reduce(operator.iadd, list(cls.cdte_defects.values()), [])
        cls.CdTe_extrinsic_defect_list = functools.reduce(
            operator.iadd, list(cls.cdte_extrinsic_defects.values()), []
        )

        cls.V_Cd_dict = cls.cdte_doped_defect_dict["vacancies"][0]
        cls.Int_Cd_2_dict = cls.cdte_doped_defect_dict["interstitials"][1]
        # Refactor to Defect() objects
        cls.V_Cd = input.generate_defect_object(cls.V_Cd_dict, cls.cdte_doped_defect_dict["bulk"])
        cls.V_Cd.user_charges = cls.V_Cd_dict["charges"]
        cls.V_Cd_entry = input._get_defect_entry_from_defect(cls.V_Cd, cls.V_Cd.user_charges[0])
        cls.V_Cd_entry_neutral = input._get_defect_entry_from_defect(cls.V_Cd, 0)
        cls.V_Cd_entries = [
            input._get_defect_entry_from_defect(cls.V_Cd, c) for c in cls.V_Cd.user_charges
        ]
        cls.Int_Cd_2 = input.generate_defect_object(cls.Int_Cd_2_dict, cls.cdte_doped_defect_dict["bulk"])
        cls.Int_Cd_2.user_charges = cls.Int_Cd_2.user_charges
        cls.Int_Cd_2_entry = input._get_defect_entry_from_defect(
            cls.Int_Cd_2, cls.Int_Cd_2.user_charges[0]
        )
        cls.Int_Cd_2_entries = [
            input._get_defect_entry_from_defect(cls.Int_Cd_2, c) for c in cls.Int_Cd_2.user_charges
        ]
        # Setup structures and add oxidation states (as pymatgen-analysis-defects does it)
        cls.V_Cd_struc = Structure.from_file(os.path.join(cls.VASP_CDTE_DATA_DIR, "CdTe_V_Cd_POSCAR"))
        cls.V_Cd_minus0pt5_struc_rattled = Structure.from_file(
            os.path.join(cls.VASP_CDTE_DATA_DIR, "CdTe_V_Cd_-50%_Distortion_Rattled_POSCAR")
        )
        cls.V_Cd_dimer_struc_0pt1_rattled = Structure.from_file(
            os.path.join(cls.VASP_CDTE_DATA_DIR, "CdTe_V_Cd_Dimer_Rattled_0pt1_POSCAR")
        )
        cls.V_Cd_dimer_struc_0pt25_rattled = Structure.from_file(
            os.path.join(cls.VASP_CDTE_DATA_DIR, "CdTe_V_Cd_Dimer_Rattled_0pt25_POSCAR")
        )
        cls.V_Cd_minus0pt5_struc_0pt1_rattled = Structure.from_file(
            os.path.join(
                cls.VASP_CDTE_DATA_DIR,
                "CdTe_V_Cd_-50%_Distortion_stdev0pt1_Rattled_POSCAR",
            )
        )
        cls.V_Cd_minus0pt5_struc_kwarged = Structure.from_file(
            os.path.join(cls.VASP_CDTE_DATA_DIR, "CdTe_V_Cd_-50%_Kwarged_POSCAR")
        )
        cls.V_Cd_dimer_struc_kwarged = Structure.from_file(
            os.path.join(cls.VASP_CDTE_DATA_DIR, "CdTe_V_Cd_Dimer_0p15_kwarged_POSCAR")
        )
        cls.Int_Cd_2_struc = Structure.from_file(
            os.path.join(cls.VASP_CDTE_DATA_DIR, "CdTe_Int_Cd_2_POSCAR")
        )
        cls.Int_Cd_2_minus0pt6_struc_rattled = Structure.from_file(
            os.path.join(cls.VASP_CDTE_DATA_DIR, "CdTe_Int_Cd_2_-60%_Distortion_Rattled_POSCAR")
        )
        cls.Int_Cd_2_minus0pt6_NN_10_struc_unrattled = Structure.from_file(
            os.path.join(cls.VASP_CDTE_DATA_DIR, "CdTe_Int_Cd_2_-60%_Distortion_NN_10_POSCAR")
        )

        # get example INCAR:
        cls.V_Cd_INCAR_file = os.path.join(cls.VASP_CDTE_DATA_DIR, "vac_1_Cd_0/default_INCAR")
        cls.V_Cd_INCAR = Incar.from_file(cls.V_Cd_INCAR_file)
        assert cls.V_Cd_INCAR["ROPT"] == [1e-3] * 2  # previous issue with ROPT

        # Setup distortion parameters
        cls.V_Cd_distortion_parameters = {
            "unique_site": np.array([0.0, 0.0, 0.0]),
            "num_distorted_neighbours": 2,
            "distorted_atoms": [[32, "Te"], [41, "Te"]],
            "dimer_distorted_atoms": [[32, "Te"], [41, "Te"]],  # Dimer-related info
        }
        cls.Int_Cd_2_normal_distortion_parameters = {
            "unique_site": cls.Int_Cd_2_dict["unique_site"].frac_coords,
            "num_distorted_neighbours": 2,
            "distorted_atoms": [[9 + 1, "Cd"], [21 + 1, "Cd"]],
            # +1 for atom indices because interstitial is added at the beginning of the structure
            "defect_site_index": 0,
        }
        cls.Int_Cd_2_NN_10_distortion_parameters = {
            "unique_site": cls.Int_Cd_2_dict["unique_site"].frac_coords,
            "num_distorted_neighbours": 10,
            "distorted_atoms": [
                (9 + 1, "Cd"),
                (21 + 1, "Cd"),
                (28 + 1, "Cd"),
                (0 + 1, "Cd"),
                (13 + 1, "Cd"),
                (23 + 1, "Cd"),
                (29 + 1, "Cd"),
                (1 + 1, "Cd"),
                (2 + 1, "Cd"),
                (4 + 1, "Cd"),
                # +1 because interstitial is added at the beginning of the structure
            ],
            "defect_site_index": 0,
        }

        # Note that Int_Cd_2 has been chosen as a test case, because the first few nonzero bond
        # distances are the interstitial bonds, rather than the bulk bond length, so here we are
        # also testing that the package correctly ignores these and uses the bulk bond length of
        # 2.8333... for d_min in the structure rattling functions.

        cls.cdte_defect_folders_old_names = [  # but with "+" for positive charges
            "as_1_Cd_on_Te_-1",
            "as_1_Cd_on_Te_-2",
            "as_1_Cd_on_Te_0",
            "as_1_Cd_on_Te_+1",
            "as_1_Cd_on_Te_+2",
            "as_1_Cd_on_Te_+3",
            "as_1_Cd_on_Te_+4",
            "as_1_Te_on_Cd_-1",
            "as_1_Te_on_Cd_-2",
            "as_1_Te_on_Cd_0",
            "as_1_Te_on_Cd_+1",
            "as_1_Te_on_Cd_+2",
            "as_1_Te_on_Cd_+3",
            "as_1_Te_on_Cd_+4",
            "Int_Cd_1_0",
            "Int_Cd_1_+1",
            "Int_Cd_1_+2",
            "Int_Cd_2_0",
            "Int_Cd_2_+1",
            "Int_Cd_2_+2",
            "Int_Cd_3_0",
            "Int_Cd_3_+1",
            "Int_Cd_3_+2",
            "Int_Te_1_-1",
            "Int_Te_1_-2",
            "Int_Te_1_0",
            "Int_Te_1_+1",
            "Int_Te_1_+2",
            "Int_Te_1_+3",
            "Int_Te_1_+4",
            "Int_Te_1_+5",
            "Int_Te_1_+6",
            "Int_Te_2_-1",
            "Int_Te_2_-2",
            "Int_Te_2_0",
            "Int_Te_2_+1",
            "Int_Te_2_+2",
            "Int_Te_2_+3",
            "Int_Te_2_+4",
            "Int_Te_2_+5",
            "Int_Te_2_+6",
            "Int_Te_3_-1",
            "Int_Te_3_-2",
            "Int_Te_3_0",
            "Int_Te_3_+1",
            "Int_Te_3_+2",
            "Int_Te_3_+3",
            "Int_Te_3_+4",
            "Int_Te_3_+5",
            "Int_Te_3_+6",
            "vac_1_Cd_-1",
            "vac_1_Cd_-2",
            "vac_1_Cd_0",
            "vac_1_Cd_+1",
            "vac_1_Cd_+2",
            "vac_2_Te_-1",
            "vac_2_Te_-2",
            "vac_2_Te_0",
            "vac_2_Te_+1",
            "vac_2_Te_+2",
        ]
        cls.new_names_old_names_CdTe = {
            "v_Cd": "vac_1_Cd",
            "v_Te": "vac_2_Te",
            "Cd_Te": "as_1_Cd_on_Te",
            "Te_Cd": "as_1_Te_on_Cd",
            "Cd_i_Td_Cd2.83": "Int_Cd_1",
            "Cd_i_C3v": "Int_Cd_2",
            "Cd_i_Td_Te2.83": "Int_Cd_3",
            "Te_i_Td_Cd2.83": "Int_Te_1",
            "Te_i_C3v": "Int_Te_2",
            "Te_i_Td_Te2.83": "Int_Te_3",
        }
        cls.new_full_names_old_names_CdTe = {
            "v_Cd_Td_Te2.83": "vac_1_Cd",
            "v_Te_Td_Cd2.83": "vac_2_Te",
            "Cd_Te_Td_Cd2.83": "as_1_Cd_on_Te",
            "Te_Cd_Td_Te2.83": "as_1_Te_on_Cd",
            "Cd_i_Td_Cd2.83": "Int_Cd_1",
            "Cd_i_C3v_Cd2.71": "Int_Cd_2",
            "Cd_i_Td_Te2.83": "Int_Cd_3",
            "Te_i_Td_Cd2.83": "Int_Te_1",
            "Te_i_C3v_Cd2.71": "Int_Te_2",
            "Te_i_Td_Te2.83": "Int_Te_3",
        }
        cls.cdte_defect_folders = [  # different charge states!
            "Cd_Te_-2",
            "Cd_Te_-1",
            "Cd_Te_0",
            "Cd_Te_+1",
            "Cd_Te_+2",
            "Cd_Te_+3",
            "Cd_Te_+4",
            "Te_Cd_-2",
            "Te_Cd_-1",
            "Te_Cd_0",
            "Te_Cd_+1",
            "Te_Cd_+2",
            "Te_Cd_+3",
            "Te_Cd_+4",
            "Cd_i_Td_Cd2.83_-1",
            "Cd_i_Td_Cd2.83_0",
            "Cd_i_Td_Cd2.83_+1",
            "Cd_i_Td_Cd2.83_+2",
            "Cd_i_C3v_-1",
            "Cd_i_C3v_0",
            "Cd_i_C3v_+1",
            "Cd_i_C3v_+2",
            "Cd_i_Td_Te2.83_-1",
            "Cd_i_Td_Te2.83_0",
            "Cd_i_Td_Te2.83_+1",
            "Cd_i_Td_Te2.83_+2",
            "Te_i_Td_Cd2.83_-2",
            "Te_i_Td_Cd2.83_-1",
            "Te_i_Td_Cd2.83_0",
            "Te_i_Td_Cd2.83_+1",
            "Te_i_Td_Cd2.83_+2",
            "Te_i_Td_Cd2.83_+3",
            "Te_i_Td_Cd2.83_+4",
            "Te_i_Td_Cd2.83_+5",
            "Te_i_Td_Cd2.83_+6",
            "Te_i_C3v_-2",
            "Te_i_C3v_-1",
            "Te_i_C3v_0",
            "Te_i_C3v_+1",
            "Te_i_C3v_+2",
            "Te_i_C3v_+3",
            "Te_i_C3v_+4",
            "Te_i_C3v_+5",
            "Te_i_C3v_+6",
            "Te_i_Td_Te2.83_-2",
            "Te_i_Td_Te2.83_-1",
            "Te_i_Td_Te2.83_0",
            "Te_i_Td_Te2.83_+1",
            "Te_i_Td_Te2.83_+2",
            "Te_i_Td_Te2.83_+3",
            "Te_i_Td_Te2.83_+4",
            "Te_i_Td_Te2.83_+5",
            "Te_i_Td_Te2.83_+6",
            "v_Cd_-2",
            "v_Cd_-1",
            "v_Cd_0",
            "v_Cd_+1",
            "v_Cd_+2",
            "v_Te_-2",
            "v_Te_-1",
            "v_Te_0",
            "v_Te_+1",
            "v_Te_+2",
        ]

        # Get the current locale setting
        cls.original_locale = locale.getlocale(locale.LC_CTYPE)  # should be UTF-8

        cls.Ag_Sb_AgSbTe2_m2_defect_entry = loadfn(f"{cls.DATA_DIR}/Ag_Sb_Cs_Te2.90_-2.json")
        # Generate defect entry for V_Cd in CdSeTe
        defect_structure = Structure.from_file(os.path.join(cls.VASP_DIR, "CdSeTe_v_Cd.POSCAR"))
        coords = [0.986350003237154, 0.4992578370461876, 0.9995065238765345]
        bulk = defect_structure.copy()
        bulk.append("Cd", coords, coords_are_cartesian=False)
        defect = input.identify_defect(
            defect_structure=defect_structure,
            bulk_structure=bulk,
        )
        # Generate a defect entry for each charge state
        cls.V_Cd_in_CdSeTe_entry = input._get_defect_entry_from_defect(defect=defect, charge_state=0)

        cls.Fe3O4_defect_entry = loadfn(f"{cls.DATA_DIR}/Fe3O4_v_Fe.json")

    def tearDown(self) -> None:
        # reset locale:
        try:
            locale.setlocale(locale.LC_CTYPE, self.original_locale)  # should be UTF-8
        except locale.Error:
            locale.setlocale(locale.LC_CTYPE, "C")  # Fallback to a safe default

        # remove test-generated defect folders if present
        for i in self.cdte_defect_folders_old_names + self.cdte_defect_folders:
            if_present_rm(i)
        for i in os.listdir():
            if os.path.isdir(i) and any(x in i for x in ["v_Te", "v_Cd", "vac_1_Cd", "Ag_Sb"]):
                if_present_rm(i)
        for fname in os.listdir("./"):
            if fname.endswith(("json", "png")):
                os.remove(f"./{fname}")  # distortion_metadata, SnB_generate*.json, left-over plots
        if_present_rm("test_path")  # remove test_path if present

        regen_defect_folder_names = [
            get_defect_name_from_entry(self.cdte_defects[old_key][0], relaxed=False)
            for old_key in self.new_names_old_names_CdTe.values()
        ]
        for i in os.listdir():
            if os.path.isdir(i) and any(x in i for x in regen_defect_folder_names):
                if_present_rm(i)

        if_present_rm("new_distorted_Int_Cd_2_struc_POSCAR")

    def _check_dimer_length(self, structure, elements, dimer_length_string):
        assert (
            next(
                iter(
                    next(
                        iter(
                            get_homoionic_bonds(  # check dimer bond length
                                structure,
                                elements=elements,
                            ).values()
                        )
                    ).values()
                )
            )
            == dimer_length_string
        )

    def test_most_common_oxi(self):
        assert input.most_common_oxi("Cd") == +2
        assert input.most_common_oxi("Te") == -2
        assert input.most_common_oxi("Cl") == -1
        assert input.most_common_oxi("Al") == +3
        assert input.most_common_oxi("Mg") == +2
        assert input.most_common_oxi("Si") == +4
        assert input.most_common_oxi("Ca") == +2
        assert input.most_common_oxi("Fe") == +3
        assert input.most_common_oxi("Ni") == +2
        assert input.most_common_oxi("Cu") == +1
        assert input.most_common_oxi("Ag") == +1
        assert input.most_common_oxi("Zn") == +2
        assert input.most_common_oxi("Pb") == +2
        assert input.most_common_oxi("Hg") == +2
        assert input.most_common_oxi("O") == -2
        assert input.most_common_oxi("S") == -2
        assert input.most_common_oxi("Se") == -2
        assert input.most_common_oxi("N") == -3
        # no ICSD oxidation state in pymatgen for Au, At, so uses
        # element_obj.common_oxidation_states[0]:
        assert input.most_common_oxi("Au") == 3
        assert input.most_common_oxi("At") == -1
        assert input.most_common_oxi("Po") == -2
        assert input.most_common_oxi("Ac") == +3
        assert input.most_common_oxi("Fr") == +1
        assert input.most_common_oxi("Ra") == +2

    def test_get_sc_defect_coords(self):
        defect_entry = copy.deepcopy(self.V_Cd_entry)
        intput_frac_coords = defect_entry.sc_defect_frac_coords
        defect_entry.sc_defect_frac_coords = None
        defect_entry.charge_state = 0
        Dist = input.Distortions(
            defect_entries=[
                defect_entry,
            ]
        )
        defect_dict, _ = Dist.apply_distortions()
        output_frac_coords = defect_dict["v_Cd_Td_Te2.83"]["defect_supercell_site"].frac_coords
        assert intput_frac_coords.tolist() == output_frac_coords.tolist()

    @patch("builtins.print")
    def test_calc_number_electrons(self, mock_print):
        """Test _calc_number_electrons function."""
        oxidation_states = {"Cd": +2, "Te": -2}
        for defect, electron_change in [
            ("vac_1_Cd", -2),
            ("vac_2_Te", 2),
            ("as_1_Cd_on_Te", 4),
            ("as_1_Te_on_Cd", -4),
            ("Int_Cd_2", 2),
            ("Int_Cd_2", 2),
            ("Int_Cd_3", 2),
            ("Int_Te_1", -2),
            ("Int_Te_2", -2),
            ("Int_Te_3", -2),
        ]:
            for defect_type, defect_list in self.cdte_doped_defect_dict.items():
                if defect_type != "bulk":
                    for i in defect_list:
                        if i["name"] == defect:
                            defect_object = input.generate_defect_object(
                                i, self.cdte_doped_defect_dict["bulk"]
                            )
                            defect_entry = input._get_defect_entry_from_defect(
                                defect_object, defect_object.user_charges[0]
                            )
                            assert (
                                input._calc_number_electrons(
                                    defect_entry,
                                    defect,
                                    oxidation_states,
                                    verbose=False,  # test non-verbose
                                )
                                == -electron_change  # returns negative of electron change
                            )
                            input._calc_number_electrons(
                                defect_entry, defect, oxidation_states, verbose=True
                            )
                            mock_print.assert_called_with(
                                "Number of extra/missing electrons of "
                                f"defect {defect}: {electron_change} "
                                f"-> Δq = {-electron_change}"
                            )

    def test_calc_number_neighbours(self):
        """Test _calc_number_neighbours function."""
        assert input._calc_number_neighbours(0) == 0
        assert input._calc_number_neighbours(-2) == 2
        assert input._calc_number_neighbours(2) == 2
        assert input._calc_number_neighbours(6) == 2
        assert input._calc_number_neighbours(-6) == 2
        assert input._calc_number_neighbours(8) == 0
        assert input._calc_number_neighbours(-8) == 0
        assert input._calc_number_neighbours(4) == 4
        assert input._calc_number_neighbours(-4) == 4

    def test_distort_and_rattle_defect_entry_V_Cd(self):
        """Test distort_and_rattle_defect_entry function for V_Cd."""
        sorted_distances = np.sort(self.V_Cd_struc.distance_matrix.flatten())
        d_min = 0.8 * sorted_distances[len(self.V_Cd_struc) + 20]
        V_Cd_distorted_dict = input.distort_and_rattle_defect_entry(
            self.V_Cd_entry,
            num_nearest_neighbours=2,
            distortion_factor=0.5,
            d_min=d_min,
            verbose=True,
        )
        vac_coords = np.array([0, 0, 0])  # Cd vacancy fractional coordinates
        output = distort(self.V_Cd_struc, 2, 0.5, frac_coords=vac_coords)
        np.testing.assert_raises(
            AssertionError, np.testing.assert_array_equal, V_Cd_distorted_dict, output
        )  # Shouldn't match because rattling not done yet

        rattling_atom_indices = np.arange(0, 63)
        idx = np.isin(rattling_atom_indices, [32, 41])
        rattling_atom_indices = rattling_atom_indices[~idx]  # removed distorted Te indices
        output["distorted_structure"] = rattle(  # overwrite with distorted and rattle
            # structure
            output["distorted_structure"],
            d_min=d_min,
            active_atoms=rattling_atom_indices,
            verbose=True,
        )
        # pymatgen-analysis-defects decorates the structure with oxidation states.
        V_Cd_distorted_dict["distorted_structure"].remove_oxidation_states()
        V_Cd_distorted_dict["undistorted_structure"].remove_oxidation_states()
        np.testing.assert_equal(V_Cd_distorted_dict, output)
        assert (
            V_Cd_distorted_dict["distorted_structure"]
            != self.V_Cd_minus0pt5_struc_rattled  # this is with stdev=0.25
        )
        stdev_0pt25_V_Cd_distorted_dict = input.distort_and_rattle_defect_entry(
            self.V_Cd_entry,
            num_nearest_neighbours=2,
            distortion_factor=0.5,
            d_min=d_min,
            stdev=0.25,
            verbose=True,
        )
        assert (
            stdev_0pt25_V_Cd_distorted_dict["distorted_structure"]
            == self.V_Cd_minus0pt5_struc_rattled  # this is with stdev=0.25
        )

    def test_distort_and_rattle_defect_entry_Int_Cd_2(self):
        """Test distort_and_rattle_defect_entry function for Int_Cd_2."""
        sorted_distances = np.sort(self.Int_Cd_2_struc.distance_matrix.flatten())
        d_min = 0.8 * sorted_distances[len(self.Int_Cd_2_struc) + 20]
        Int_Cd_2_distorted_dict = input.distort_and_rattle_defect_entry(
            self.Int_Cd_2_entry,
            num_nearest_neighbours=2,
            distortion_factor=0.4,
            d_min=d_min,
            stdev=0.28333683853583164,  # 10% of CdTe bond length, default
            seed=40,  # distortion_factor * 100, default
        )
        output = distort(self.Int_Cd_2_struc, 2, 0.4, site_index=64)
        np.testing.assert_raises(
            AssertionError,
            np.testing.assert_array_equal,
            Int_Cd_2_distorted_dict,
            output,
        )  # Shouldn't match because rattling not done yet

        rattling_atom_indices = np.arange(0, 64)  # not including index 64 which is Int_Cd_2
        idx = np.isin(rattling_atom_indices, [9, 21])
        rattling_atom_indices = rattling_atom_indices[~idx]  # removed distorted Cd indices
        output["distorted_structure"] = rattle(  # overwrite with distorted and rattle
            output["distorted_structure"],
            d_min=d_min,
            active_atoms=rattling_atom_indices,
            stdev=0.28333683853583164,  # 10% of CdTe bond length, default
            seed=40,  # distortion_factor * 100, default
        )
        Int_Cd_2_distorted_dict["distorted_structure"].remove_oxidation_states()
        Int_Cd_2_distorted_dict["undistorted_structure"].remove_oxidation_states()
        # With pymatgen-analysis-defects, interstitial is added at the beginning
        # (rather than at the end) - so we need to shift all indexes + 1
        output["distorted_atoms"] = [[10, "Cd"], [22, "Cd"]]
        output["defect_site_index"] = 0
        np.testing.assert_equal(Int_Cd_2_distorted_dict, output)
        assert Int_Cd_2_distorted_dict["distorted_structure"] == self.Int_Cd_2_minus0pt6_struc_rattled
        assert output == Int_Cd_2_distorted_dict

    @patch("builtins.print")
    def test_distort_and_rattle_defect_entry_kwargs(self, mock_print):
        """Test distort_and_rattle_defect_entry function with all possible kwargs."""
        # test distortion kwargs with Int_Cd_2
        sorted_distances = np.sort(self.Int_Cd_2_struc.distance_matrix.flatten())
        d_min = 0.8 * sorted_distances[len(self.Int_Cd_2_struc) + 20]
        Int_Cd_2_distorted_dict = input.distort_and_rattle_defect_entry(
            self.Int_Cd_2_entry,
            num_nearest_neighbours=10,
            distortion_factor=0.4,
            distorted_element="Cd",
            stdev=0,  # no rattling here
            verbose=True,
            d_min=d_min,
        )
        # remove oxidation states
        Int_Cd_2_distorted_dict["distorted_structure"].remove_oxidation_states()
        Int_Cd_2_distorted_dict["undistorted_structure"].remove_oxidation_states()
        # Compare structures
        assert (
            Int_Cd_2_distorted_dict["distorted_structure"] == self.Int_Cd_2_minus0pt6_NN_10_struc_unrattled
        )
        assert Int_Cd_2_distorted_dict["undistorted_structure"] == self.Int_Cd_2_struc
        assert Int_Cd_2_distorted_dict["num_distorted_neighbours"] == 10
        assert Int_Cd_2_distorted_dict["defect_site_index"] == 0
        assert Int_Cd_2_distorted_dict.get("defect_frac_coords") is None
        assert sorted(Int_Cd_2_distorted_dict["distorted_atoms"]) == sorted(
            [
                [9 + 1, "Cd"],
                [21 + 1, "Cd"],
                [28 + 1, "Cd"],
                [0 + 1, "Cd"],
                [13 + 1, "Cd"],
                [23 + 1, "Cd"],
                [29 + 1, "Cd"],
                [1 + 1, "Cd"],
                [2 + 1, "Cd"],
                [4 + 1, "Cd"],
            ]
        )
        # Interstitial is added at the beginning - shift all indexes + 1
        mock_print.assert_called_with(
            "\tDefect Site Index / Frac Coords: 0\n"
            "            Original Neighbour Distances: [(2.71, 10, 'Cd'), (2.71, 22, 'Cd'), "
            "(2.71, 29, 'Cd'), (4.25, 1, 'Cd'), (4.25, 14, 'Cd'), (4.25, 24, 'Cd'), (4.25, 30, "
            "'Cd'), (5.36, 2, 'Cd'), (5.36, 3, 'Cd'), (5.36, 5, 'Cd')]\n"
            "            Distorted Neighbour Distances:\n\t[(1.09, 10, 'Cd'), (1.09, 22, 'Cd'), "
            "(1.09, 29, 'Cd'), (1.7, 1, 'Cd'), (1.7, 14, 'Cd'), (1.7, 24, 'Cd'), "
            "(1.7, 30, 'Cd'), (2.15, 2, 'Cd'), (2.15, 3, 'Cd'), (2.15, 5, 'Cd')]"
        )

        # test all possible rattling kwargs with V_Cd
        rattling_atom_indices = np.arange(0, 31)  # Only rattle Cd

        V_Cd_kwarg_distorted_dict = input.distort_and_rattle_defect_entry(
            self.V_Cd_entry,
            num_nearest_neighbours=2,
            distortion_factor=0.5,
            stdev=0.15,
            d_min=0.75 * 2.8333683853583165,
            nbr_cutoff=3.4,
            n_iter=3,
            active_atoms=rattling_atom_indices,
            width=0.3,
            max_attempts=10000,
            max_disp=1.0,
            seed=20,
        )
        # remove oxidation states
        V_Cd_kwarg_distorted_dict["distorted_structure"].remove_oxidation_states()
        V_Cd_kwarg_distorted_dict["undistorted_structure"].remove_oxidation_states()
        # Compare structures
        assert V_Cd_kwarg_distorted_dict["distorted_structure"] == self.V_Cd_minus0pt5_struc_kwarged
        assert V_Cd_kwarg_distorted_dict["undistorted_structure"] == self.V_Cd_struc
        assert V_Cd_kwarg_distorted_dict["num_distorted_neighbours"] == 2
        assert V_Cd_kwarg_distorted_dict.get("defect_site_index") is None
        vac_coords = np.array([0, 0, 0])  # Cd vacancy fractional coordinates
        np.testing.assert_array_equal(V_Cd_kwarg_distorted_dict.get("defect_frac_coords"), vac_coords)

    def test_distort_and_rattle_defect_entry_V_Cd_dimer(self):
        """
        Test distort_and_rattle_defect_entry function with dimer distortion
        for V_Cd.
        """
        sorted_distances = np.sort(self.V_Cd_struc.distance_matrix.flatten())
        d_min = 0.8 * sorted_distances[len(self.V_Cd_struc) + 20]
        V_Cd_distorted_dict = input.distort_and_rattle_defect_entry(
            self.V_Cd_entry,
            num_nearest_neighbours=2,
            distortion_factor="dimer",
            d_min=d_min,
            verbose=True,
        )
        self._check_dimer_length(V_Cd_distorted_dict["distorted_structure"], ["Te"], "2.76 A")

        vac_coords = np.array([0, 0, 0])  # Cd vacancy fractional coordinates
        output = apply_dimer_distortion(structure=self.V_Cd_struc, frac_coords=vac_coords)
        np.testing.assert_raises(
            AssertionError, np.testing.assert_array_equal, V_Cd_distorted_dict, output
        )  # Shouldn't match because rattling not done yet

        rattling_atom_indices = np.arange(0, 63)
        idx = np.isin(rattling_atom_indices, [41, 32])
        rattling_atom_indices = rattling_atom_indices[~idx]  # removed distorted Te indices
        output["distorted_structure"] = rattle(  # overwrite with distorted and rattle
            # structure
            output["distorted_structure"],
            d_min=d_min,
            active_atoms=rattling_atom_indices,
            verbose=True,
        )
        # pymatgen-analysis-defects decorates the structure with oxidation states.
        V_Cd_distorted_dict["distorted_structure"].remove_oxidation_states()
        V_Cd_distorted_dict["undistorted_structure"].remove_oxidation_states()
        np.testing.assert_equal(V_Cd_distorted_dict, output)
        stdev_0pt25_V_Cd_distorted_dict = input.distort_and_rattle_defect_entry(
            self.V_Cd_entry,
            num_nearest_neighbours=2,
            distortion_factor="dimer",
            d_min=d_min,
            stdev=0.25,
            verbose=True,
        )
        assert (
            stdev_0pt25_V_Cd_distorted_dict["distorted_structure"]
            == self.V_Cd_dimer_struc_0pt25_rattled  # this is with stdev=0.25
        )
        self._check_dimer_length(stdev_0pt25_V_Cd_distorted_dict["distorted_structure"], ["Te"], "2.76 A")

    def test_apply_snb_distortions_V_Cd(self):
        """Test apply_distortions function for V_Cd."""
        V_Cd_distorted_dict = input.apply_snb_distortions(
            self.V_Cd_entry,
            num_nearest_neighbours=2,
            # Dimer only generated by standalone ``apply_snb_distortions`` function when explicitly chosen
            bond_distortions=[-0.5, "Dimer"],
            stdev=0.25,
            verbose=True,
            seed=42,  # old default
        )
        assert self.V_Cd_entry == V_Cd_distorted_dict["Unperturbed"]
        self._check_dimer_length(V_Cd_distorted_dict["distortions"]["Dimer"], ["Te"], "2.76 A")

        distorted_V_Cd_struc = V_Cd_distorted_dict["distortions"]["Bond_Distortion_-50.0%"]
        distorted_V_Cd_struc.remove_oxidation_states()  # pymatgen-analysis-defects add ox. states
        assert self.V_Cd_struc != distorted_V_Cd_struc
        assert self.V_Cd_minus0pt5_struc_rattled == distorted_V_Cd_struc
        np.testing.assert_equal(
            V_Cd_distorted_dict["distortion_parameters"],
            self.V_Cd_distortion_parameters,
        )

        V_Cd_0pt1_distorted_dict = input.apply_snb_distortions(
            self.V_Cd_entry,
            num_nearest_neighbours=2,
            # Dimer only generated by standalone ``apply_snb_distortions`` function when explicitly chosen
            bond_distortions=[-0.5, "Dimer"],
            stdev=0.1,
            verbose=True,
            seed=42,  # old default
        )
        distorted_V_Cd_struc = V_Cd_0pt1_distorted_dict["distortions"]["Bond_Distortion_-50.0%"]
        distorted_V_Cd_struc.remove_oxidation_states()
        assert self.V_Cd_struc != distorted_V_Cd_struc
        assert self.V_Cd_minus0pt5_struc_0pt1_rattled == distorted_V_Cd_struc

        distorted_V_Cd_dimer_struc = V_Cd_0pt1_distorted_dict["distortions"]["Dimer"]
        self._check_dimer_length(distorted_V_Cd_dimer_struc, ["Te"], "2.76 A")
        distorted_V_Cd_dimer_struc.remove_oxidation_states()
        # distorted_V_Cd_dimer_struc.to(
        #     os.path.join(self.VASP_CDTE_DATA_DIR, "CdTe_V_Cd_Dimer_Rattled_0pt1_POSCAR")
        # )  # to update (last time was update to estimated dimer bond lengths)
        assert self.V_Cd_dimer_struc_0pt1_rattled == distorted_V_Cd_dimer_struc
        np.testing.assert_equal(
            V_Cd_0pt1_distorted_dict["distortion_parameters"],
            self.V_Cd_distortion_parameters,
        )

        V_Cd_3_neighbours_distorted_dict = input.apply_snb_distortions(
            self.V_Cd_entry,
            num_nearest_neighbours=3,
            bond_distortions=[-0.5],
            stdev=0.25,  # old default
            verbose=True,
            seed=42,  # old default
        )
        V_Cd_3_neighbours_distortion_parameters = copy.deepcopy(self.V_Cd_distortion_parameters)
        V_Cd_3_neighbours_distortion_parameters.pop("dimer_distorted_atoms")  # no dimer this time
        V_Cd_3_neighbours_distortion_parameters["num_distorted_neighbours"] = 3
        V_Cd_3_neighbours_distortion_parameters["distorted_atoms"] += [(51, "Te")]
        np.testing.assert_equal(
            V_Cd_3_neighbours_distorted_dict["distortion_parameters"],
            V_Cd_3_neighbours_distortion_parameters,
        )

        with patch("builtins.print") as mock_print:
            distortion_range = np.arange(-0.6, 0.61, 0.1)
            V_Cd_distorted_dict = input.apply_snb_distortions(
                self.V_Cd_entry,
                num_nearest_neighbours=2,
                bond_distortions=[*list(distortion_range), "Dimer"],
                verbose=True,
            )
        print(mock_print.call_args_list)  # for debugging

        prev_struc = V_Cd_distorted_dict["Unperturbed"].sc_entry.structure
        for distortion in distortion_range:
            key = f"Bond_Distortion_{round(distortion, 3) + 0:.1%}"
            assert key in V_Cd_distorted_dict["distortions"]
            assert prev_struc != V_Cd_distorted_dict["distortions"][key]
            prev_struc = V_Cd_distorted_dict["distortions"][key]  # different structure for each
            # distortion
            mock_print.assert_any_call(f"--Distortion {round(distortion, 3) + 0:.1%}")
        mock_print.assert_any_call("--Distortion Dimer")  # Check Dimer

        # plus some hard-coded checks
        assert "Bond_Distortion_-60.0%" in V_Cd_distorted_dict["distortions"]
        assert "Bond_Distortion_60.0%" in V_Cd_distorted_dict["distortions"]
        # test zero distortion is written as positive zero (not "-0.0%")
        assert "Bond_Distortion_0.0%" in V_Cd_distorted_dict["distortions"]
        # Check Dimer added for vacancies
        assert "Dimer" in V_Cd_distorted_dict["distortions"]
        self._check_dimer_length(V_Cd_distorted_dict["distortions"]["Dimer"], ["Te"], "2.76 A")

    def test_apply_snb_distortions_V_Cd_kwargs(self):
        """
        Test apply_snb_distortions function for V_Cd with distorted_element
        kwargs set to ["Cd", "Te"], giving same behaviour.
        """
        V_Cd_distorted_dict = input.apply_snb_distortions(
            self.V_Cd_entry,
            num_nearest_neighbours=2,
            bond_distortions=[-0.5],
            stdev=0.25,
            verbose=True,
            seed=42,  # old default
            distorted_element=["Cd", "Te"],
        )
        assert self.V_Cd_entry == V_Cd_distorted_dict["Unperturbed"]
        distorted_V_Cd_struc = V_Cd_distorted_dict["distortions"]["Bond_Distortion_-50.0%"]
        distorted_V_Cd_struc.remove_oxidation_states()  # pymatgen-analysis-defects add ox. states
        assert self.V_Cd_struc != distorted_V_Cd_struc
        assert self.V_Cd_minus0pt5_struc_rattled == distorted_V_Cd_struc

    def test_apply_snb_distortions_Int_Cd_2(self):
        """Test apply_distortions function for Int_Cd_2."""
        Int_Cd_2_distorted_dict = input.apply_snb_distortions(
            self.Int_Cd_2_entry,
            num_nearest_neighbours=2,
            bond_distortions=[-0.6],
            stdev=0.28333683853583164,  # 10% of CdTe bond length, default
            seed=40,  # distortion_factor * 100, default
            verbose=True,
        )
        assert self.Int_Cd_2_entry == Int_Cd_2_distorted_dict["Unperturbed"]
        distorted_Int_Cd_2_struc = Int_Cd_2_distorted_dict["distortions"]["Bond_Distortion_-60.0%"]
        distorted_Int_Cd_2_struc.remove_oxidation_states()
        assert self.Int_Cd_2_struc != distorted_Int_Cd_2_struc
        distorted_Int_Cd_2_struc.to("new_distorted_Int_Cd_2_struc_POSCAR")
        assert self.Int_Cd_2_minus0pt6_struc_rattled == distorted_Int_Cd_2_struc
        np.testing.assert_equal(
            Int_Cd_2_distorted_dict["distortion_parameters"],
            self.Int_Cd_2_normal_distortion_parameters,
        )
        # Check Dimer distortion only added to vacancies by default
        assert "Dimer" not in Int_Cd_2_distorted_dict["distortions"]

    def test_apply_snb_distortions_default_seed_per_distortion(self):
        """
        Test that by default each bond distortion is rattled with its own seed
        (``int(distortion_factor * 100)``), and that a user-specified ``seed``
        (even 0) is used for all distortions.
        """
        bond_distortions = [-0.6, -0.3, 0.0, 0.3]
        with patch.object(
            input, "distort_and_rattle_defect_entry", wraps=input.distort_and_rattle_defect_entry
        ) as mock_distort_and_rattle:
            V_Cd_distorted_dict = input.apply_snb_distortions(
                self.V_Cd_entry, num_nearest_neighbours=2, bond_distortions=[*bond_distortions, "Dimer"]
            )
        seeds = [call.kwargs["seed"] for call in mock_distort_and_rattle.call_args_list]
        assert seeds == [40, 70, 100, 130, 0]

        # rattle displacements should differ between distortions, not just the distorted neighbours:
        minus_60_struc = V_Cd_distorted_dict["distortions"]["Bond_Distortion_-60.0%"]
        for dist in ["-30.0%", "0.0%"]:
            frac_diffs = V_Cd_distorted_dict["distortions"][f"Bond_Distortion_{dist}"].frac_coords
            frac_diffs = frac_diffs - minus_60_struc.frac_coords
            frac_diffs -= np.round(frac_diffs)
            cart_diffs = minus_60_struc.lattice.get_cartesian_coords(frac_diffs)
            assert np.sum(np.linalg.norm(cart_diffs, axis=1) > 1e-4) > 2  # > num_nearest_neighbours

        with patch.object(
            input, "distort_and_rattle_defect_entry", wraps=input.distort_and_rattle_defect_entry
        ) as mock_distort_and_rattle:
            input.apply_snb_distortions(
                self.V_Cd_entry, num_nearest_neighbours=2, bond_distortions=bond_distortions, seed=0
            )
        assert {call.kwargs["seed"] for call in mock_distort_and_rattle.call_args_list} == {0}

    @patch("builtins.print")
    def test_apply_snb_distortions_kwargs(self, mock_print):
        """Test distort_and_rattle_defect_entry function with all possible kwargs."""
        # test distortion kwargs with Int_Cd_2
        Int_Cd_2_distorted_dict = input.apply_snb_distortions(
            copy.deepcopy(self.Int_Cd_2_entry),
            num_nearest_neighbours=10,
            bond_distortions=[-0.6],
            distorted_element="Cd",
            stdev=0,  # no rattling here
            verbose=True,
        )
        assert (
            self.Int_Cd_2_entry.sc_entry.structure
            == Int_Cd_2_distorted_dict["Unperturbed"].sc_entry.structure
        )
        assert self.Int_Cd_2_entry.defect == Int_Cd_2_distorted_dict["Unperturbed"].defect
        distorted_Int_Cd_2_struc = Int_Cd_2_distorted_dict["distortions"]["Bond_Distortion_-60.0%"]
        distorted_Int_Cd_2_struc.remove_oxidation_states()
        assert self.Int_Cd_2_struc != distorted_Int_Cd_2_struc
        assert self.Int_Cd_2_minus0pt6_NN_10_struc_unrattled == distorted_Int_Cd_2_struc
        np.testing.assert_equal(
            Int_Cd_2_distorted_dict["distortion_parameters"],
            self.Int_Cd_2_NN_10_distortion_parameters,
        )
        mock_print.assert_called_with(
            "\tDefect Site Index / Frac Coords: 0\n"
            "            Original Neighbour Distances: [(2.71, 10, 'Cd'), (2.71, 22, 'Cd'), "
            "(2.71, 29, 'Cd'), (4.25, 1, 'Cd'), (4.25, 14, 'Cd'), (4.25, 24, 'Cd'), (4.25, 30, "
            "'Cd'), (5.36, 2, 'Cd'), (5.36, 3, 'Cd'), (5.36, 5, 'Cd')]\n"
            "            Distorted Neighbour Distances:\n\t[(1.09, 10, 'Cd'), (1.09, 22, 'Cd'), "
            "(1.09, 29, 'Cd'), (1.7, 1, 'Cd'), (1.7, 14, 'Cd'), (1.7, 24, 'Cd'), "
            "(1.7, 30, 'Cd'), (2.15, 2, 'Cd'), (2.15, 3, 'Cd'), (2.15, 5, 'Cd')]"
        )

        # test all possible rattling kwargs with V_Cd
        rattling_atom_indices = np.arange(0, 31)  # Only rattle Cd

        V_Cd_kwarg_distorted_dict = input.apply_snb_distortions(
            self.V_Cd_entry,
            num_nearest_neighbours=2,
            bond_distortions=[-0.5, "Dimer"],
            stdev=0.15,
            d_min=0.75 * 2.8333683853583165,
            nbr_cutoff=3.4,
            n_iter=3,
            active_atoms=rattling_atom_indices,
            width=0.3,
            max_attempts=10000,
            max_disp=1.0,
            seed=20,
            verbose=True,
        )
        assert (
            self.V_Cd_entry.sc_entry.structure
            == V_Cd_kwarg_distorted_dict["Unperturbed"].sc_entry.structure
        )
        assert self.V_Cd_entry.defect == V_Cd_kwarg_distorted_dict["Unperturbed"].defect
        distorted_V_Cd_struc = V_Cd_kwarg_distorted_dict["distortions"]["Bond_Distortion_-50.0%"]
        distorted_V_Cd_struc.remove_oxidation_states()
        assert self.V_Cd_struc != distorted_V_Cd_struc
        assert self.V_Cd_minus0pt5_struc_kwarged == distorted_V_Cd_struc

        distorted_V_Cd_dimer_struc = V_Cd_kwarg_distorted_dict["distortions"]["Dimer"]
        self._check_dimer_length(distorted_V_Cd_dimer_struc, ["Te"], "2.76 A")
        distorted_V_Cd_dimer_struc.remove_oxidation_states()
        # distorted_V_Cd_dimer_struc.to(
        #     os.path.join(self.VASP_CDTE_DATA_DIR, "CdTe_V_Cd_Dimer_0p15_kwarged_POSCAR")
        # )  # to update (last time was update to estimated dimer bond lengths)
        assert self.V_Cd_dimer_struc_kwarged == distorted_V_Cd_dimer_struc
        np.testing.assert_equal(
            V_Cd_kwarg_distorted_dict["distortion_parameters"],
            self.V_Cd_distortion_parameters,
        )

    def test_apply_snb_distortions_V_Cd_dimer(self):
        """Test apply_distortions function for V_Cd."""
        sorted_distances = np.sort(self.V_Cd_struc.distance_matrix.flatten())
        d_min = float(0.8 * sorted_distances[len(self.V_Cd_struc) + 20])
        V_Cd_distorted_dict = input.apply_snb_distortions(
            self.V_Cd_entry,
            num_nearest_neighbours=2,
            bond_distortions=[
                "dimer",
            ],
            d_min=d_min,
            stdev=0.25,
            verbose=True,
            seed=42,  # old default
        )
        assert self.V_Cd_entry == V_Cd_distorted_dict["Unperturbed"]

        distorted_V_Cd_dimer_struc = V_Cd_distorted_dict["distortions"]["Dimer"]
        self._check_dimer_length(distorted_V_Cd_dimer_struc, ["Te"], "2.76 A")
        distorted_V_Cd_dimer_struc.remove_oxidation_states()  # pymatgen-analysis-defects add ox. states
        assert self.V_Cd_struc != distorted_V_Cd_dimer_struc
        distortion_parameters_dict = V_Cd_distorted_dict["distortion_parameters"]
        assert "num_distorted_neighbours" not in distortion_parameters_dict
        assert distortion_parameters_dict["dimer_distorted_atoms"] == [
            [32, "Te"],
            [41, "Te"],
        ]  # order of elements not important
        # distorted_V_Cd_dimer_struc.to(
        #     os.path.join(self.VASP_CDTE_DATA_DIR, "CdTe_V_Cd_Dimer_Rattled_0pt25_POSCAR")
        # )  # to update (last time was to ensure dimer atoms not included in rattling)
        assert self.V_Cd_dimer_struc_0pt25_rattled == distorted_V_Cd_dimer_struc

    def test_apply_snb_distortions_indexes(self):
        """Test selecting indices of atoms to distort."""
        dist_dict = input.apply_snb_distortions(
            defect_entry=self.V_Cd_in_CdSeTe_entry,
            distorted_atoms=[33, 57],  # Te, Se
            num_nearest_neighbours=2,
            bond_distortions=[
                0.1,
            ],
            verbose=True,
        )
        assert dist_dict["distortion_parameters"]["distorted_atoms"] == [[57, "Se"], [33, "Te"]]

    # test create_folder and create_vasp_input simultaneously:
    def test_create_vasp_input(self):
        """Test create_vasp_input function."""
        # Create doped/PyCDT-style defect dict:
        supercell = self.V_Cd_dict["supercell"]
        poscar_comment = (
            self.V_Cd_dict["name"]
            + str(self.V_Cd_dict["bulk_supercell_site"].frac_coords)
            + "_-dNELECT="  # change in NELECT from bulk supercell
            + str(0)
        )
        vasp_defect_inputs = {
            "vac_1_Cd_0": {
                "Defect Structure": supercell,
                "POSCAR Comment": poscar_comment,
                "Charge State": 0,
            }
        }
        V_Cd_updated_charged_defect_dict = _update_struct_defect_dict(
            vasp_defect_inputs["vac_1_Cd_0"],
            self.V_Cd_minus0pt5_struc_rattled,
            "V_Cd Rattled",
        )
        V_Cd_charged_defect_dict = {"Bond_Distortion_-50.0%": V_Cd_updated_charged_defect_dict}
        assert not os.path.exists("vac_1_Cd_0")
        with warnings.catch_warnings(record=True) as w:
            input._create_vasp_input(
                "vac_1_Cd_0",
                distorted_defect_dict=V_Cd_charged_defect_dict,
            )
        # ROPT written as plain floats, as some pymatgen(-core) versions misparse "2*1e-3" / "1e-3 1e-3":
        with open("vac_1_Cd_0/Bond_Distortion_-50.0%/INCAR") as f:
            assert "ROPT = 0.001 0.001\n" in f.read()
        assert Incar.from_file("vac_1_Cd_0/Bond_Distortion_-50.0%/INCAR")["ROPT"] == [1e-3] * 2
        V_Cd_POSCAR = self._check_V_Cd_rattled_poscar("vac_1_Cd_0/Bond_Distortion_-50.0%")
        kpoints = Kpoints.from_file("vac_1_Cd_0/Bond_Distortion_-50.0%/KPOINTS")
        assert kpoints.kpts == [(1, 1, 1)]

        # ROPT was written as `1 -3 1 -3` with some pymatgen versions (which mis-parsed "1e-3 1e-3"); INCAR
        # is written for neutral defects even without POTCARs:
        with open("vac_1_Cd_0/Bond_Distortion_-50.0%/INCAR") as f:
            assert "ROPT = 0.001 0.001\n" in f.read()
        ropt = Incar.from_file("vac_1_Cd_0/Bond_Distortion_-50.0%/INCAR")["ROPT"]
        assert ropt in ([1e-3] * 2, "0.001 0.001")  # str with older pymatgen versions

        if _potcars_available():
            generated_INCAR = Incar.from_file("vac_1_Cd_0/Bond_Distortion_-50.0%/INCAR")
            assert generated_INCAR == self.V_Cd_INCAR

            # check if POTCARs have been written:
            potcar = Potcar.from_file("vac_1_Cd_0/Bond_Distortion_-50.0%/POTCAR")
            assert set(potcar.as_dict()["symbols"]) == {
                input.default_potcar_dict["POTCAR"][el_symbol]
                for el_symbol in V_Cd_POSCAR.structure.symbol_set
            }
        else:  # test POTCAR warning
            print([str(warning.message) for warning in w])
            assert len(w) == 2  # general POTCAR warning and NELECT/NUPDOWN INCAR warning
            assert any(
                "POTCAR directory not set up with pymatgen" in str(warning.message) for warning in w
            )

        # test with kwargs:
        kwarg_incar_settings = {
            "IBRION": 42,
            "LVHAR": True,
            "LWAVE": True,
            "LCHARG": True,
            "AEXX": 0.35,
        }
        with warnings.catch_warnings(record=True) as w:
            input._create_vasp_input(
                "vac_1_Cd_0",
                distorted_defect_dict=V_Cd_charged_defect_dict,
                user_incar_settings=kwarg_incar_settings,
                user_potcar_settings={"Cd": "Cd_sv_GW", "Te": "Te_GW"},
            )
        self._check_V_Cd_folder_renaming(
            w,
            "A previously-generated defect distortions folder vac_1_Cd_0 exists in ",
            ", and the Unperturbed defect structure could not be matched to the current defect species: "
            "vac_1_Cd_0. These are assumed to be inequivalent defects, so the previous vac_1_Cd_0 will "
            "be renamed to vac_1_Cda_0 and ShakeNBreak files for the current defect will be saved to "
            "vac_1_Cdb_0, to prevent overwriting.",
        )
        V_Cd_kwarg_folder = "vac_1_Cdb_0/Bond_Distortion_-50.0%"
        V_Cd_POSCAR = self._check_V_Cd_rattled_poscar(V_Cd_kwarg_folder)
        kpoints = Kpoints.from_file(f"{V_Cd_kwarg_folder}/KPOINTS")
        assert kpoints.kpts == [(1, 1, 1)]

        if _potcars_available():
            assert self.V_Cd_INCAR != Incar.from_file(f"{V_Cd_kwarg_folder}/INCAR")
            kwarged_INCAR = self.V_Cd_INCAR.copy()
            kwarged_INCAR.update(kwarg_incar_settings)
            # NELECT has changed due to POTCARs, but NELECT not set (by default) for neutral defects in
            # doped >=3.1, so doesn't need to be updated here:
            assert kwarged_INCAR == Incar.from_file(f"{V_Cd_kwarg_folder}/INCAR")

            # check if POTCARs have been written:
            potcar = Potcar.from_file(f"{V_Cd_kwarg_folder}/POTCAR")
            assert set(potcar.as_dict()["symbols"]) == {
                "Cd_sv_GW",  # PBE_64 set now has "GW" with Cd_sv_GW POTCAR symbol (previously didn't)
                "Te_GW",
            }
        else:  # test POTCAR warning
            assert any(
                "POTCAR directory not set up with pymatgen" in str(warning.message) for warning in w
            )

        # test 'KSPACING' in user_incar_settings ignores gamma-only relaxation
        input._create_vasp_input(
            defect_name="vac_1_Cd_0",
            distorted_defect_dict=V_Cd_charged_defect_dict,
            user_incar_settings={"KSPACING": 0.2},
            output_path="kspacing_path",
        )
        assert not os.path.exists("kspacing_path/vac_1_Cd_0/Bond_Distortion_-50.0%/KPOINTS")
        assert Incar.from_file("kspacing_path/vac_1_Cd_0/Bond_Distortion_-50.0%/INCAR")["KSPACING"] == 0.2
        if_present_rm("kspacing_path")

        # test both 'KSPACING' and 'user_kpoints_settings' set: warning, KPOINTS used & KSPACING removed
        with warnings.catch_warnings(record=True) as w:
            input._create_vasp_input(
                defect_name="vac_1_Cd_0",
                distorted_defect_dict=V_Cd_charged_defect_dict,
                user_incar_settings={"KSPACING": 0.2},
                user_kpoints_settings={"reciprocal_density": 100},
                output_path="kspacing_path",
            )
        assert any("Both KSPACING and user_kpoints_settings are set" in str(i.message) for i in w)
        assert Kpoints.from_file("kspacing_path/vac_1_Cd_0/Bond_Distortion_-50.0%/KPOINTS").kpts == [
            (2, 2, 2)
        ]
        assert "KSPACING" not in Incar.from_file("kspacing_path/vac_1_Cd_0/Bond_Distortion_-50.0%/INCAR")
        if_present_rm("kspacing_path")

        # test 'user_kpoint_settings' overwrites default gamma-only relaxation
        input._create_vasp_input(
            defect_name="vac_1_Cd_0",
            distorted_defect_dict=V_Cd_charged_defect_dict,
            user_kpoints_settings=Kpoints.monkhorst_automatic(kpts=(2, 2, 2)),
            output_path="kpts_path",
        )
        kpoints = Kpoints.from_file("kpts_path/vac_1_Cd_0/Bond_Distortion_-50.0%/KPOINTS")
        assert kpoints.kpts == [(2, 2, 2)]
        if_present_rm("kpts_path")

        # test output_path option
        input._create_vasp_input(
            "vac_1_Cd_0",
            distorted_defect_dict=V_Cd_charged_defect_dict,
            user_incar_settings=kwarg_incar_settings,
            output_path="test_path",
        )
        V_Cd_POSCAR = self._check_V_Cd_rattled_poscar("test_path/vac_1_Cd_0/Bond_Distortion_-50.0%")
        kpoints = Kpoints.from_file("test_path/vac_1_Cd_0/Bond_Distortion_-50.0%/KPOINTS")
        assert kpoints.kpts == [(1, 1, 1)]

        if _potcars_available():
            assert self.V_Cd_INCAR != Incar.from_file("test_path/vac_1_Cd_0/Bond_Distortion_-50.0%/INCAR")
            kwarged_INCAR = self.V_Cd_INCAR.copy()
            kwarged_INCAR.update(kwarg_incar_settings)
            assert kwarged_INCAR == Incar.from_file("test_path/vac_1_Cd_0/Bond_Distortion_-50.0%/INCAR")

            # check if POTCARs have been written:
            potcar = Potcar.from_file("test_path/vac_1_Cd_0/Bond_Distortion_-50.0%/POTCAR")
            assert set(potcar.as_dict()["symbols"]) == {
                input.default_potcar_dict["POTCAR"][el_symbol]
                for el_symbol in V_Cd_POSCAR.structure.symbol_set
            }

        # Test correct handling of cases where defect folders with the same name have previously
        # been written:
        # 1. If the Unperturbed defect structure cannot be matched to the current defect species,
        #    then the previous folder will be renamed to vac_1_Cda_0 and ShakeNBreak files for the
        #    current defect will be saved to vac_1_Cdb_0, to prevent overwriting. -- Tested above
        # 2. If the Unperturbed defect structure can be matched to the current defect species,
        #    then the previous folder will be overwritten:
        os.mkdir("vac_1_Cdb_0/Unperturbed")
        unperturbed_poscar = Poscar(self.V_Cd_struc)
        unperturbed_poscar.comment = "V_Cd Original"  # will later check that this is overwritten
        unperturbed_poscar.write_file("vac_1_Cdb_0/Unperturbed/POSCAR")
        # make unperturbed defect entry:
        V_Cd_charged_defect_dict["Unperturbed"] = _update_struct_defect_dict(
            vasp_defect_inputs["vac_1_Cd_0"],
            self.V_Cd_struc,
            "V_Cd Unperturbed, Overwritten",  # to check that files have been overwritten
        )
        with warnings.catch_warnings(record=True) as w:
            input._create_vasp_input(
                "vac_1_Cd_0",
                distorted_defect_dict=V_Cd_charged_defect_dict,
                user_incar_settings={},
                user_potcar_functional="PBE_54",  # check setting POTCAR functional to one that isn't
                # present locally
            )
        self._check_V_Cd_folder_renaming(
            w,
            "The previously-generated defect distortions folder vac_1_Cdb_0 in ",
            " has the same Unperturbed defect structure as the current defect species: vac_1_Cd_0. "
            "ShakeNBreak files in vac_1_Cdb_0 will be overwritten.",
        )
        if not _potcars_available():  # test POTCAR warning
            assert any(
                "POTCAR directory not set up with pymatgen" in str(warning.message) for warning in w
            )

        assert not os.path.exists("vac_1_Cdc_0")
        V_Cd_POSCAR = Poscar.from_file("vac_1_Cdb_0/Unperturbed/POSCAR")
        assert V_Cd_POSCAR.comment == "V_Cd Unperturbed, Overwritten"
        assert len(V_Cd_POSCAR.site_symbols) == len(set(V_Cd_POSCAR.site_symbols))  # no duplicates
        assert V_Cd_POSCAR.structure == self.V_Cd_struc

        # 3. Unperturbed structures are present, but don't match. "a" and "b" present,
        # so new folder is "c" (and no renaming of current folders):
        V_Cd_charged_defect_dict["Unperturbed"] = _update_struct_defect_dict(
            vasp_defect_inputs["vac_1_Cd_0"],
            self.V_Cd_minus0pt5_struc_rattled,
            "V_Cd Rattled, New Folder",
        )
        with warnings.catch_warnings(record=True) as w:
            input._create_vasp_input(
                "vac_1_Cd_0",
                distorted_defect_dict=V_Cd_charged_defect_dict,
                user_incar_settings={},
            )
        self._check_V_Cd_folder_renaming(
            w,
            "Previously-generated defect distortions folders (vac_1_Cdb_0...) exist in ",
            ", and the Unperturbed defect structures could not be matched to the current defect species:"
            " vac_1_Cd_0. These are assumed to be inequivalent defects, so ShakeNBreak files for the"
            " current defect will be saved to vac_1_Cdc_0 to prevent overwriting.",
        )
        assert os.path.exists("vac_1_Cdc_0")
        assert not os.path.exists("vac_1_Cdd_0")
        V_Cd_prev_POSCAR = Poscar.from_file("vac_1_Cdb_0/Unperturbed/POSCAR")
        assert len(V_Cd_prev_POSCAR.site_symbols) == len(
            set(V_Cd_prev_POSCAR.site_symbols)
        )  # no duplicates
        assert V_Cd_prev_POSCAR.comment == "V_Cd Unperturbed, Overwritten"
        V_Cd_new_POSCAR = Poscar.from_file("vac_1_Cdc_0/Unperturbed/POSCAR")
        assert len(V_Cd_new_POSCAR.site_symbols) == len(set(V_Cd_new_POSCAR.site_symbols))  # no duplicates
        assert V_Cd_new_POSCAR.comment == "V_Cd Rattled, New Folder"
        assert V_Cd_new_POSCAR.structure == self.V_Cd_minus0pt5_struc_rattled

    def test_with_non_UTF_8_encoding(self):
        # Temporarily set the locale to ASCII/latin encoding (doesn't support emojis or "Γ"):
        with contextlib.suppress(locale.Error):  # not supported on GH Actions
            locale.setlocale(locale.LC_CTYPE, "en_US.US-ASCII")
            self.test_create_vasp_input()

    def _check_V_Cd_rattled_poscar(self, defect_dir):
        poscar = Poscar.from_file(f"{defect_dir}/POSCAR")
        assert len(poscar.site_symbols) == len(set(poscar.site_symbols))  # no duplicates
        assert poscar.comment == "V_Cd Rattled"
        assert poscar.structure == self.V_Cd_minus0pt5_struc_rattled
        return poscar

    def _check_V_Cd_folder_renaming(self, w, top_dir, defect_dir):
        assert any(
            f"{top_dir}{os.path.basename(os.path.abspath('.'))}{defect_dir}" in str(warning.message)
            for warning in w
        )
        assert not os.path.exists("vac_1_Cd_0")
        assert os.path.exists("vac_1_Cda_0")
        assert os.path.exists("vac_1_Cdb_0")

    def test_generate_defect_object(self):
        """Test generate_defect_object."""
        # Test interstitial
        defect = input.generate_defect_object(
            single_defect_dict=self.Int_Cd_2_dict,
            bulk_dict=self.cdte_doped_defect_dict["bulk"],
        )
        assert defect.user_charges == self.Int_Cd_2_dict["charges"]
        assert list(defect.site.frac_coords) == list(self.Int_Cd_2_dict["bulk_supercell_site"].frac_coords)
        assert str(defect.as_dict()["@class"].lower()) == self.Int_Cd_2_dict["defect_type"]
        # Test vacancy
        vacancy = self.cdte_doped_defect_dict["vacancies"][0]
        defect = input.generate_defect_object(
            single_defect_dict=vacancy,
            bulk_dict=self.cdte_doped_defect_dict["bulk"],
        )
        assert defect.user_charges == vacancy["charges"]
        assert list(defect.site.frac_coords) == list(vacancy["bulk_supercell_site"].frac_coords)
        assert str(defect.as_dict()["@class"].lower()) == vacancy["defect_type"]
        # Test substitution
        subs = self.cdte_doped_defect_dict["substitutions"][0]
        defect = input.generate_defect_object(
            single_defect_dict=subs,
            bulk_dict=self.cdte_doped_defect_dict["bulk"],
        )
        assert defect.user_charges == subs["charges"]
        assert list(defect.site.frac_coords) == list(subs["bulk_supercell_site"].frac_coords)
        assert str(defect.as_dict()["@class"].lower()) == "substitution"

    def test_oxidation_state_guessing(self):
        # Check if most common oxidation state is used when multiple possible oxidation states
        # are guessed for an element:
        with patch("builtins.print") as mock_print, warnings.catch_warnings(record=True) as w:
            dist = input.Distortions(self.Fe3O4_defect_entry)
        warning_msg = w[-1].message

        assert (
            str(warning_msg)
            == "Multiple oxidation states have been guessed for {'Fe'}. The average oxidation state"
            " (rounded to the nearest integer) will be used for these elements, which may not be"
            " appropriate!"
        )
        print(mock_print.call_args_list)  # for debugging
        mock_print.assert_called_once_with(
            "Oxidation states were not explicitly set, thus have been guessed as "
            "{'Fe': 3, 'O': -2}. If this is unreasonable you should manually set "
            "oxidation_states"
        )
        assert dist.oxidation_states == {"Fe": +3, "O": -2}

    def test_Distortions_initialisation(self):
        # test auto oxidation state determination:
        for defect_list in [
            [copy.deepcopy(entry) for entry in self.V_Cd_entries],
            [copy.deepcopy(entry) for entry in self.Int_Cd_2_entries],
        ]:
            with patch("builtins.print") as mock_print:
                dist = input.Distortions(defect_list)
            print(mock_print.call_args_list)  # for debugging
            mock_print.assert_called_once_with(
                "Oxidation states were not explicitly set, thus have been guessed as "
                "{'Cd': 2, 'Te': -2}. If this is unreasonable you should manually set "
                "oxidation_states"
            )
            assert dist.oxidation_states == {"Cd": +2, "Te": -2}

        # Test all intrinsic defects.
        # Test that different names are given to symmetry inequivalent defects
        with patch("builtins.print") as mock_print:
            dist = input.Distortions(self.cdte_defect_list)
        print(mock_print.call_args_list)  # for debugging
        mock_print.assert_any_call(
            "Oxidation states were not explicitly set, thus have been guessed as "
            "{'Cd': 2, 'Te': -2}. If this is unreasonable you should manually set "
            "oxidation_states"
        )
        assert dist.oxidation_states == {"Cd": +2, "Te": -2}

        # Test extrinsic defects
        with patch("builtins.print") as mock_print:
            extrinsic_dist = input.Distortions(
                self.CdTe_extrinsic_defect_list,
            )
        print(mock_print.call_args_list)  # for debugging
        assert extrinsic_dist.oxidation_states == {
            "Cd": 2,
            "Te": -2,
            "Zn": 2,
            "Mn": 2,
            "Al": 3,
            "Sb": 3,
            "Cl": -1,
        }
        mock_print.assert_called_once_with(
            "Oxidation states were not explicitly set, thus have been guessed as "
            "{'Cd': 2, 'Te': -2, 'Zn': 2, 'Mn': 2, 'Al': 3, 'Sb': 3, 'Cl': -1}. "
            "If this is unreasonable you should manually set oxidation_states"
        )

        # test only partial oxidation state specification and that (wrong) bulk oxidation states
        # are not overridden:
        with patch("builtins.print") as mock_print:
            extrinsic_dist = input.Distortions(
                self.CdTe_extrinsic_defect_list,
                oxidation_states={"Cd": 7, "Te": -20, "Zn": 1, "Mn": 9},
            )
        print(mock_print.call_args_list)  # for debugging
        assert extrinsic_dist.oxidation_states == {
            "Cd": 7,
            "Te": -20,
            "Zn": 1,
            "Mn": 9,
            "Al": 3,
            "Sb": 3,
            "Cl": -1,
        }

        # test no print statement when all oxidation states set

        with patch("builtins.print") as mock_print:
            dist = input.Distortions(
                [copy.deepcopy(self.V_Cd_entry), copy.deepcopy(self.Int_Cd_2_entry)],
                oxidation_states={"Cd": 2, "Te": -2},
            )
        print(mock_print.call_args_list)  # for debugging
        mock_print.assert_not_called()

        # test extrinsic interstitial defect:
        fake_extrinsic_interstitial_subdict = self.cdte_doped_defect_dict["interstitials"][0].copy()
        fake_extrinsic_interstitial_subdict["site_specie"] = "Li"
        fake_extrinsic_interstitial_site = fake_extrinsic_interstitial_subdict["supercell"]["structure"][
            -1
        ]
        fake_extrinsic_interstitial_site = PeriodicSite(
            "Li",
            fake_extrinsic_interstitial_site.coords,
            fake_extrinsic_interstitial_site.lattice,
        )
        fake_extrinsic_interstitial_subdict["bulk_supercell_site"] = fake_extrinsic_interstitial_site
        fake_extrinsic_interstitial_subdict["unique_site"] = fake_extrinsic_interstitial_site
        fake_extrinsic_interstitial_subdict["name"] = "Int_Li_1"
        fake_extrinsic_interstitial_list = self.cdte_defect_list.copy()
        [
            fake_extrinsic_interstitial_list.append(
                input._get_defect_entry_from_defect(
                    defect=input.generate_defect_object(
                        fake_extrinsic_interstitial_subdict,
                        self.cdte_doped_defect_dict["bulk"],
                    ),
                    charge_state=charge,
                )
            )
            for charge in fake_extrinsic_interstitial_subdict["charges"]
        ]
        with patch("builtins.print") as mock_print:
            dist = input.Distortions(fake_extrinsic_interstitial_list)
        print(mock_print.call_args_list)  # for debugging
        mock_print.assert_any_call(
            "Oxidation states were not explicitly set, thus have been guessed as {'Cd': 2, "
            "'Te': -2, 'Li': 1}. If this is unreasonable you should manually set "
            "oxidation_states"
        )

        # test Distortions() initialised fine with a single Defect
        dist = input.Distortions(self.V_Cd_entries)
        assert np.isclose(
            dist.defects_dict["v_Cd_Td_Te2.83"][0].sc_defect_frac_coords,
            self.cdte_defects["vac_1_Cd"][0].sc_defect_frac_coords,
        ).all()
        assert dist.defects_dict["v_Cd_Td_Te2.83"][0].defect == self.cdte_defects["vac_1_Cd"][0].defect

    def test_Distortions_single_atom_primitive(self):
        # test initialising Distortions with a single atom primitive cell
        # also serves to test the DefectEntry generation workflow in the example notebook
        Cu_primitive = Structure.from_file(f"{self.DATA_DIR}/vasp/Cu_prim_POSCAR")
        vac_gen = VacancyGenerator()
        vacancies = vac_gen.get_defects(Cu_primitive)
        v_Cu = vacancies[0]

        defect_supercell = v_Cu.get_supercell_structure(
            min_length=10,  # in Angstrom
            max_atoms=120,
            min_atoms=20,
            force_diagonal=False,
            dummy_species="X",
        )

        defect_entry = _get_defect_entry_from_defect(
            defect=v_Cu,
            charge_state=0,
            defect_supercell=defect_supercell,
        )

        with patch("builtins.print") as mock_print:
            dist = input.Distortions(
                [
                    defect_entry,
                ]
            )
        print(mock_print.call_args_list)  # for debugging
        oxi_state_warning_message = (
            "Oxidation states were not explicitly set, thus have been guessed as {'Cu': 0}. If "
            "this is unreasonable you should manually set oxidation_states"
        )
        try:
            mock_print.assert_called_once_with(oxi_state_warning_message)
        except AssertionError:
            mock_print.assert_any_call(oxi_state_warning_message.replace("0.0", "0"))

        assert dist.oxidation_states == {"Cu": 0}
        assert np.isclose(dist.stdev, 0.2529625487091717, rtol=0, atol=5e-8)
        assert "v_Cu" in dist.defects_dict
        assert len(dist.defects_dict["v_Cu"][0].sc_entry.structure) == 107

    def test_Distortions_intermetallic(self):
        # test initialising Distortions with an intermetallic
        # (where pymatgen oxidation state guessing fails)
        # also serves to test the DefectEntry generation workflow in the example notebook
        atoms = bulk("Cu")
        atoms = make_supercell(atoms, [[2, 0, 0], [0, 2, 0], [0, 0, 2]])
        atoms.set_chemical_symbols(["Cu", "Ag"] * 4)

        aaa = AseAtomsAdaptor()
        cuag_structure = aaa.get_structure(atoms)
        vac_gen = VacancyGenerator()
        vacancies = vac_gen.get_defects(cuag_structure)

        defect_entries = []
        for vacancy in vacancies:
            defect_supercell = vacancy.get_supercell_structure(
                min_length=7,  # in Angstrom
                max_atoms=120,
                min_atoms=20,
                force_diagonal=False,
                dummy_species="X",
            )

            defect_entries.append(
                _get_defect_entry_from_defect(
                    defect=vacancy,
                    charge_state=0,
                    defect_supercell=defect_supercell,
                )
            )

        with patch("builtins.print") as mock_print:
            dist = input.Distortions(defect_entries)
        print(mock_print.call_args_list)  # for debugging
        mock_print.assert_called_once_with(
            "Oxidation states were not explicitly set, thus have been guessed as "
            "{'Cu': 0, 'Ag': 0}. If this is unreasonable you should manually set oxidation_states"
        )

        assert dist.oxidation_states == {"Cu": 0, "Ag": 0}
        assert np.isclose(dist.stdev, 0.2552655480083435, rtol=0, atol=5e-8)
        assert "v_Cu" in dist.defects_dict
        assert "v_Ag" in dist.defects_dict
        assert len(dist.defects_dict["v_Cu"][0].sc_entry.structure) == 31
        assert len(dist.defects_dict["v_Ag"][0].sc_entry.structure) == 31

    def test_Distortions_dimer(self):
        """Test initialising Distortions with a dimer distortion."""
        dist = input.Distortions(
            defect_entries=[self.V_Cd_entry_neutral],
            bond_distortions=[
                "Dimer",
            ],
        )
        assert dist.bond_distortions == ["Dimer"]
        defects_dict, _metadata_dict = dist.apply_distortions()
        V_Cd_dimer_structure = defects_dict["v_Cd_Td_Te2.83"]["charges"][0]["structures"]["distortions"][
            "Dimer"
        ]
        self._check_dimer_length(V_Cd_dimer_structure, ["Te"], "2.76 A")

        # test custom dimer bond length:
        dist = input.Distortions(
            defect_entries=[self.V_Cd_entry_neutral],
            bond_distortions=[
                "Dimer",
            ],
            dimer_bond_length=1.5,
        )
        assert dist.bond_distortions == ["Dimer"]
        defects_dict, _metadata_dict = dist.apply_distortions()
        V_Cd_dimer_structure = defects_dict["v_Cd_Td_Te2.83"]["charges"][0]["structures"]["distortions"][
            "Dimer"
        ]
        self._check_dimer_length(V_Cd_dimer_structure, ["Te"], "1.5 A")

        # quick test with V_Te:
        dist = input.Distortions(
            defect_entries=self.cdte_defects["vac_2_Te"],
            bond_distortions=[
                "Dimer",
            ],
            dimer_bond_length=3,
        )
        assert dist.bond_distortions == ["Dimer"]
        defects_dict, _metadata_dict = dist.apply_distortions()
        V_Te_dimer_structure = defects_dict["v_Te_Td_Cd2.83"]["charges"][0]["structures"]["distortions"][
            "Dimer"
        ]
        self._check_dimer_length(V_Te_dimer_structure, ["Cd"], "3.0 A")

    def test_write_vasp_files(self):
        """Test ``write_vasp_files()`` method."""
        oxidation_states = {"Cd": +2, "Te": -2}
        bond_distortions = list(np.arange(-0.6, 0.601, 0.05))

        # Use customised names for defects
        dist = input.Distortions(
            self.cdte_defects,
            oxidation_states=oxidation_states,
            bond_distortions=bond_distortions,
            local_rattle=False,
            stdev=0.25,  # old default
            seed=42,  # old default
        )
        with patch("builtins.print") as mock_print, warnings.catch_warnings(record=True) as w:
            _, distortion_metadata = dist.write_vasp_files(
                user_incar_settings={"ENCUT": 212, "IBRION": 0, "EDIFF": 1e-4},
            )
        print(mock_print.call_args_list)  # for debugging

        # check if expected folders were created:
        assert set(self.cdte_defect_folders_old_names).issubset(set(os.listdir()))
        # check expected info printing:
        mock_print.assert_any_call(
            "Applying ShakeNBreak...",
            "Will apply the following bond distortions:",
            "['-0.6', '-0.55', '-0.5', '-0.45', '-0.4', '-0.35', '-0.3', "
            "'-0.25', '-0.2', '-0.15', '-0.1', '-0.05', '0.0', '0.05', "
            "'0.1', '0.15', '0.2', '0.25', '0.3', '0.35', '0.4', '0.45', "
            "'0.5', '0.55', '0.6'].",
            "Then, will rattle with a std dev of 0.25 Angstrom \n",
        )
        mock_print.assert_any_call("\033[1m" + "\nDefect: vac_1_Cd" + "\033[0m")  # bold print
        mock_print.assert_any_call(
            "\033[1m" + "Number of missing electrons in neutral state: 2" + "\033[0m"
        )
        mock_print.assert_any_call(
            "\nDefect vac_1_Cd in charge state: -2. Number of distorted neighbours: 0"
        )
        mock_print.assert_any_call(
            "\nDefect vac_1_Cd in charge state: -1. Number of distorted neighbours: 1"
        )
        mock_print.assert_any_call(
            "\nDefect vac_1_Cd in charge state: 0. Number of distorted neighbours: 2"
        )
        # test correct distorted neighbours based on oxidation states:
        mock_print.assert_any_call(
            "\nDefect vac_2_Te in charge state: -2. Number of distorted neighbours: 4"
        )
        mock_print.assert_any_call(
            "\nDefect as_1_Cd_on_Te in charge state: -2. Number of distorted neighbours: 2"
        )
        mock_print.assert_any_call(
            "\nDefect as_1_Te_on_Cd in charge state: -2. Number of distorted neighbours: 2"
        )
        mock_print.assert_any_call(
            "\nDefect Int_Cd_1 in charge state: 0. Number of distorted neighbours: 2"
        )
        mock_print.assert_any_call(
            "\nDefect Int_Te_1 in charge state: -2. Number of distorted neighbours: 0"
        )

        # check if correct files were created:
        V_Cd_Bond_Distortion_folder = "vac_1_Cd_0/Bond_Distortion_-50.0%"
        assert os.path.exists(V_Cd_Bond_Distortion_folder)
        V_Cd_POSCAR = Poscar.from_file(f"{V_Cd_Bond_Distortion_folder}/POSCAR")
        assert len(V_Cd_POSCAR.site_symbols) == len(set(V_Cd_POSCAR.site_symbols))  # no duplicates
        assert V_Cd_POSCAR.comment == "-50.0% N(Distort)=2 ~[0.0,0.0,0.0]"  # default
        assert V_Cd_POSCAR.structure == self.V_Cd_minus0pt5_struc_rattled
        kpoints = Kpoints.from_file(f"{V_Cd_Bond_Distortion_folder}/KPOINTS")
        assert kpoints.kpts == [(1, 1, 1)]

        if _potcars_available():
            assert self.V_Cd_INCAR != Incar.from_file(f"{V_Cd_Bond_Distortion_folder}/INCAR")
            kwarged_INCAR = self.V_Cd_INCAR.copy()
            kwarged_INCAR.update({"ENCUT": 212, "IBRION": 0, "EDIFF": 1e-4})
            assert kwarged_INCAR == Incar.from_file(f"{V_Cd_Bond_Distortion_folder}/INCAR")

            # check if POTCARs have been written:
            potcar = Potcar.from_file(f"{V_Cd_Bond_Distortion_folder}/POTCAR")
            assert set(potcar.as_dict()["symbols"]) == {
                input.default_potcar_dict["POTCAR"][el_symbol]
                for el_symbol in V_Cd_POSCAR.structure.symbol_set
            }
        else:  # test POTCAR warning
            assert any(
                "POTCAR directory not set up with pymatgen" in str(warning.message) for warning in w
            )

        Int_Cd_2_0_Bond_Distortion_folder = "Int_Cd_2_0/Bond_Distortion_-60.0%"
        assert os.path.exists(Int_Cd_2_0_Bond_Distortion_folder)
        Int_Cd_2_POSCAR = Poscar.from_file(f"{Int_Cd_2_0_Bond_Distortion_folder}/POSCAR")
        assert len(Int_Cd_2_POSCAR.site_symbols) == len(set(Int_Cd_2_POSCAR.site_symbols))  # no duplicates
        assert Int_Cd_2_POSCAR.comment == "-60.0% N(Distort)=2 ~[0.8,0.2,0.8]"
        assert (  # Int_Cd_2_minus0pt6_struc_rattled is with new default `stdev` & `seed`
            Int_Cd_2_POSCAR.structure != self.Int_Cd_2_minus0pt6_struc_rattled
        )
        kpoints = Kpoints.from_file(f"{Int_Cd_2_0_Bond_Distortion_folder}/KPOINTS")
        assert kpoints.kpts == [(1, 1, 1)]

        if _potcars_available():
            kwarged_INCAR = self.V_Cd_INCAR.copy()
            Int_Cd_2_INCAR = Incar.from_file(f"{Int_Cd_2_0_Bond_Distortion_folder}/INCAR")
            assert kwarged_INCAR != Int_Cd_2_INCAR

            kwarged_INCAR.update({"ENCUT": 212, "IBRION": 0, "EDIFF": 1e-4})
            assert kwarged_INCAR == Int_Cd_2_INCAR

            # check if POTCARs have been written:
            potcar = Potcar.from_file(f"{Int_Cd_2_0_Bond_Distortion_folder}/POTCAR")
            assert set(potcar.as_dict()["symbols"]) == {
                input.default_potcar_dict["POTCAR"][el_symbol]
                for el_symbol in V_Cd_POSCAR.structure.symbol_set
            }

        # check quiet output with verbose=False
        self.tearDown()
        with patch("builtins.print") as mock_print:
            dist.write_vasp_files(verbose=False)
        print(mock_print.call_args_list)  # for debugging
        mock_print.assert_not_called()

        # Test `Rattled` folder not generated for non-fully-ionised defects,
        # and only `Rattled` and `Unperturbed` folders generated for fully-ionised defects
        self.tearDown()
        assert not set(self.cdte_defect_folders_old_names).issubset(set(os.listdir()))
        reduced_V_Cd = copy.copy(self.V_Cd)
        reduced_V_Cd.user_charges = [0, -2]
        reduced_V_Cd_entries = [
            input._get_defect_entry_from_defect(reduced_V_Cd, c) for c in reduced_V_Cd.user_charges
        ]
        dist = input.Distortions(
            {"vac_1_Cd": reduced_V_Cd_entries},
            local_rattle=False,
            stdev=0.25,  # old default
            seed=42,  # old default
        )
        _, distortion_metadata = dist.write_vasp_files(
            user_kpoints_settings={"reciprocal_density": 100},
            verbose=False,
        )
        assert Kpoints.from_file("vac_1_Cd_0/Bond_Distortion_-50.0%/KPOINTS").kpts == [(2, 2, 2)]
        # check if expected folders were created
        V_Cd_minus0pt5_POSCAR = Poscar.from_file("vac_1_Cd_0/Bond_Distortion_-50.0%/POSCAR")
        assert len(V_Cd_minus0pt5_POSCAR.site_symbols) == len(
            set(V_Cd_minus0pt5_POSCAR.site_symbols)
        )  # no duplicates
        assert V_Cd_minus0pt5_POSCAR.structure == self.V_Cd_minus0pt5_struc_rattled
        assert V_Cd_minus0pt5_POSCAR.comment == "-50.0% N(Distort)=2 ~[0.0,0.0,0.0]"  # default

        assert not os.path.exists("vac_1_Cd_0/Rattled")
        assert os.path.exists("vac_1_Cd_0/Bond_Distortion_-50.0%")
        assert os.path.exists("vac_1_Cd_0/Unperturbed")

        assert os.path.exists("vac_1_Cd_-2/Rattled")
        assert not os.path.exists("vac_1_Cd_-2/Bond_Distortion_-50.0%")
        assert os.path.exists("vac_1_Cd_-2/Unperturbed")

        # test rattle kwargs:
        reduced_V_Cd = copy.copy(self.V_Cd)
        reduced_V_Cd.user_charges = [0]
        reduced_V_Cd_entry = input._get_defect_entry_from_defect(
            reduced_V_Cd, reduced_V_Cd.user_charges[0]
        )
        rattling_atom_indices = np.arange(0, 31)  # Only rattle Cd
        dist = input.Distortions(
            {
                "vac_1_Cd": [
                    reduced_V_Cd_entry,
                ]
            },
            oxidation_states=oxidation_states,
            bond_distortions=bond_distortions,
            stdev=0.15,
            d_min=0.75 * 2.8333683853583165,
            nbr_cutoff=3.4,
            n_iter=3,
            active_atoms=rattling_atom_indices,
            width=0.3,
            max_attempts=10000,
            max_disp=1.0,
            seed=20,
            local_rattle=False,
        )
        _, distortion_metadata = dist.write_vasp_files(
            verbose=False,
        )
        V_Cd_kwarged_POSCAR = Poscar.from_file("vac_1_Cd_0/Bond_Distortion_-50.0%/POSCAR")
        assert len(V_Cd_kwarged_POSCAR.site_symbols) == len(
            set(V_Cd_kwarged_POSCAR.site_symbols)
        )  # no duplicates
        assert (
            V_Cd_kwarged_POSCAR.structure.get_sorted_structure()
            == self.V_Cd_minus0pt5_struc_kwarged.get_sorted_structure()
        )
        rounded_bond_distortions = np.around(bond_distortions, 3)
        np.testing.assert_equal(
            distortion_metadata["distortion_parameters"]["bond_distortions"],
            rounded_bond_distortions,
        )

        # test other kwargs:
        reduced_Int_Cd_2 = copy.deepcopy(self.Int_Cd_2)
        reduced_Int_Cd_2.user_charges = [
            1,
        ]
        reduced_Int_Cd_2_entries = [
            input._get_defect_entry_from_defect(reduced_Int_Cd_2, c) for c in reduced_Int_Cd_2.user_charges
        ]

        with patch("builtins.print") as mock_Int_Cd_2_print, warnings.catch_warnings(record=True) as w:
            dist = input.Distortions(
                {"Int_Cd_2": reduced_Int_Cd_2_entries},
                oxidation_states=oxidation_states,
                distortion_increment=0.25,
                distorted_elements={"Int_Cd_2": ["Cd"]},
                dict_number_electrons_user={"Int_Cd_2": 3},
                local_rattle=False,
                stdev=0.25,  # old default
                seed=42,  # old default
            )
            _, distortion_metadata = dist.write_vasp_files(
                verbose=True,
                user_potcar_settings={"Cd": "Cd_sv_GW", "Te": "Te_GW"},
                user_potcar_functional="PBE_52",
            )

        kwarged_Int_Cd_2_dict = {
            "distortion_parameters": {
                "distortion_increment": 0.25,
                "bond_distortions": [-0.5, -0.25, 0.0, 0.25, 0.5, "Dimer (for vacancies)"],
                "local_rattle": False,
                "mc_rattle_parameters": {"stdev": 0.25, "seed": 42},
            },
            "defects": {
                "Int_Cd_2": {
                    "unique_site": self.Int_Cd_2_dict["bulk_supercell_site"].frac_coords,
                    "charges": {
                        1: {
                            "num_nearest_neighbours": 4,
                            "distorted_atoms": [
                                (10, "Cd"),
                                (22, "Cd"),
                                (29, "Cd"),
                                (1, "Cd"),
                            ],  # Defect added at index 0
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
                                "mc_rattle_parameters": {"stdev": 0.25, "seed": 42},
                            },
                        },
                    },
                    "defect_site_index": 1,
                },  # Defect added at index 0
                "vac_1_Cd": {
                    "unique_site": [0.0, 0.0, 0.0],
                    "charges": {
                        0: {
                            "num_nearest_neighbours": 2,
                            "distorted_atoms": [[32, "Te"], [41, "Te"]],
                            "distortion_parameters": {
                                "distortion_increment": None,
                                "bond_distortions": [
                                    -0.6,
                                    -0.55,
                                    -0.5,
                                    -0.45,
                                    -0.4,
                                    -0.35,
                                    -0.3,
                                    -0.25,
                                    -0.2,
                                    -0.15,
                                    -0.1,
                                    -0.05,
                                    0.0,
                                    0.05,
                                    0.1,
                                    0.15,
                                    0.2,
                                    0.25,
                                    0.3,
                                    0.35,
                                    0.4,
                                    0.45,
                                    0.5,
                                    0.55,
                                    0.6,  # no Dimer because this was explicit distortions list
                                ],
                                "local_rattle": False,
                                "mc_rattle_parameters": {
                                    "stdev": 0.15,
                                    "width": 0.3,
                                    "max_attempts": 10000,
                                    "max_disp": 1.0,
                                    "seed": 20,
                                    "d_min": 2.1250262890187375,
                                    "nbr_cutoff": 3.4,
                                    "n_iter": 3,
                                    "active_atoms": np.array(
                                        [
                                            0,
                                            1,
                                            2,
                                            3,
                                            4,
                                            5,
                                            6,
                                            7,
                                            8,
                                            9,
                                            10,
                                            11,
                                            12,
                                            13,
                                            14,
                                            15,
                                            16,
                                            17,
                                            18,
                                            19,
                                            20,
                                            21,
                                            22,
                                            23,
                                            24,
                                            25,
                                            26,
                                            27,
                                            28,
                                            29,
                                            30,
                                        ]
                                    ),
                                },
                            },
                        },
                    },
                },
            },
        }
        np.testing.assert_equal(
            distortion_metadata["defects"]["Int_Cd_2"]["charges"][
                1
            ],  # check defect in distortion_defect_dict
            kwarged_Int_Cd_2_dict["defects"]["Int_Cd_2"]["charges"][1],
        )
        assert os.path.exists("distortion_metadata.json")
        # check defects from old metadata file are in new metadata file
        metadata = loadfn("distortion_metadata.json")
        for defect in metadata["defects"].values():
            defect["charges"] = {int(k): v for k, v in defect["charges"].items()}
            # json converts integer keys to strings

        np.testing.assert_equal(
            metadata["distortion_parameters"], kwarged_Int_Cd_2_dict["distortion_parameters"]
        )

        for defect in kwarged_Int_Cd_2_dict["defects"]:
            for charge in kwarged_Int_Cd_2_dict["defects"][defect]["charges"]:
                species_metadata = metadata["defects"][defect]["charges"][charge]
                species_kwarged_data = kwarged_Int_Cd_2_dict["defects"][defect]["charges"][charge]
                print(
                    f"Comparing:\n{species_metadata['distortion_parameters']} and:\n"
                    f"{species_kwarged_data['distortion_parameters']}"
                )
                np.testing.assert_equal(  # defect in distortion_defect_dict
                    species_metadata,
                    species_kwarged_data,
                )

        # check expected info printing:
        mock_Int_Cd_2_print.assert_any_call(
            "Applying ShakeNBreak...",
            "Will apply the following bond distortions:",
            "['-0.5', '-0.25', '0.0', '0.25', '0.5', 'Dimer (for vacancies)'].",
            "Then, will rattle with a std dev of 0.25 Angstrom \n",
        )
        mock_Int_Cd_2_print.assert_any_call("\033[1m" + "\nDefect: Int_Cd_2" + "\033[0m")
        mock_Int_Cd_2_print.assert_any_call(
            "\033[1m" + "Number of missing electrons in neutral state: 3" + "\033[0m"
        )
        mock_Int_Cd_2_print.assert_any_call(
            "\nDefect Int_Cd_2 in charge state: +1. Number of distorted neighbours: 4"
        )
        mock_Int_Cd_2_print.assert_any_call("--Distortion -50.0%")
        mock_Int_Cd_2_print.assert_any_call(
            "\tDefect Site Index / Frac Coords: 0\n"
            "            Original Neighbour Distances: [(2.71, 10, 'Cd'), (2.71, 22, 'Cd'), "
            "(2.71, 29, 'Cd'), (4.25, 1, 'Cd')]\n"
            "            Distorted Neighbour Distances:\n\t[(1.36, 10, 'Cd'), (1.36, 22, 'Cd'), "
            "(1.36, 29, 'Cd'), (2.13, 1, 'Cd')]"
        )  # Defect added at index 0, so atom indexing + 1 wrt original structure
        # check correct folder was created:
        assert os.path.exists("Int_Cd_2_+1/Unperturbed")
        _int_Cd_2_POSCAR = Poscar.from_file("Int_Cd_2_+1/Unperturbed/POSCAR")  # test POSCAR loaded fine
        assert len(_int_Cd_2_POSCAR.site_symbols) == len(
            set(_int_Cd_2_POSCAR.site_symbols)
        )  # no duplicates
        kpoints = Kpoints.from_file("Int_Cd_2_+1/Unperturbed/KPOINTS")
        assert kpoints.kpts == [(1, 1, 1)]

        if _potcars_available():
            int_Cd_2_INCAR = Incar.from_file("Int_Cd_2_+1/Unperturbed/INCAR")
            v_Cd_INCAR = self.V_Cd_INCAR.copy()
            assert v_Cd_INCAR != int_Cd_2_INCAR

            # NELECT and NUPDOWN differs for the two defects:
            v_Cd_INCAR.pop("NUPDOWN")
            int_Cd_2_INCAR.pop("NELECT")  # NELECT not set for V_Cd_0, but is for Cd_i_+2
            int_Cd_2_INCAR.pop("NUPDOWN")
            assert v_Cd_INCAR == int_Cd_2_INCAR

            # check if POTCARs have been written:
            potcar = Potcar.from_file("Int_Cd_2_+1/Unperturbed/POTCAR")
            assert set(potcar.as_dict()["symbols"]) == {"Cd_sv_GW", "Te_GW"}
        else:  # test POTCAR warning
            assert any(
                "POTCAR directory not set up with pymatgen" in str(warning.message) for warning in w
            )

        # check correct output for "extra" electrons and positive charge state:
        with patch("builtins.print") as mock_Int_Cd_2_print:
            dist = input.Distortions(
                {"Int_Cd_2": reduced_Int_Cd_2_entries},
                oxidation_states=oxidation_states,
                local_rattle=False,
                stdev=0.25,  # old default
                seed=42,  # old default
            )
            _, distortion_metadata = dist.write_vasp_files(
                verbose=True,
            )
            assert os.path.exists("distortion_metadata.json")
            # check expected info printing:
            mock_Int_Cd_2_print.assert_any_call("\033[1m" + "\nDefect: Int_Cd_2" + "\033[0m")
            mock_Int_Cd_2_print.assert_any_call(
                "\033[1m" + "Number of extra electrons in neutral state: 2" + "\033[0m"
            )
            mock_Int_Cd_2_print.assert_any_call(
                "\nDefect Int_Cd_2 in charge state: +1. Number of distorted neighbours: 1"
            )

        # test renaming of old distortion_metadata.json file if present
        dist = input.Distortions({"Int_Cd_2": reduced_Int_Cd_2_entries})
        with patch("builtins.print") as mock_Int_Cd_2_print:
            _, distortion_metadata = dist.write_vasp_files()
        assert os.path.exists("distortion_metadata.json")
        current_datetime = dt.datetime.now().strftime("%Y-%m-%d-%H-%M")
        current_datetime_minus1min = (dt.datetime.now() - dt.timedelta(minutes=1)).strftime(
            "%Y-%m-%d-%H-%M"
        )
        assert os.path.exists(f"./distortion_metadata_{current_datetime}.json") or os.path.exists(
            f"./distortion_metadata_{current_datetime_minus1min}.json"
        )
        assert any(  # old metadata file renamed, as rattle settings (distortion_parameters) differ
            f"Will rename old metadata file to distortion_metadata_{current_datetime}.json" in call[0][0]
            or f"Will rename old metadata file to distortion_metadata_{current_datetime_minus1min}.json"
            in call[0][0]
            for call in mock_Int_Cd_2_print.call_args_list
        )

        # test output_path parameter:
        for i in self.cdte_defect_folders_old_names:
            if_present_rm(i)  # remove test-generated defect folders
        dist = input.Distortions(
            {"vac_1_Cd": reduced_V_Cd_entries},
            oxidation_states=oxidation_states,
            bond_distortions=bond_distortions,
            stdev=0.15,
            d_min=0.75 * 2.8333683853583165,
            nbr_cutoff=3.4,
            n_iter=3,
            active_atoms=rattling_atom_indices,
            width=0.3,
            max_attempts=10000,
            max_disp=1.0,
            seed=20,
            local_rattle=False,
        )
        _, distortion_metadata = dist.write_vasp_files(
            output_path="test_path",
            verbose=False,
        )
        assert os.path.exists("test_path/vac_1_Cd_0/Bond_Distortion_-50.0%")
        assert os.path.exists("test_path/distortion_metadata.json")
        V_Cd_kwarged_POSCAR = Poscar.from_file("test_path/vac_1_Cd_0/Bond_Distortion_-50.0%/POSCAR")
        assert len(V_Cd_kwarged_POSCAR.site_symbols) == len(
            set(V_Cd_kwarged_POSCAR.site_symbols)
        )  # no duplicates
        assert (
            V_Cd_kwarged_POSCAR.structure.get_sorted_structure()
            == self.V_Cd_minus0pt5_struc_kwarged.get_sorted_structure()
        )

    def test_write_vasp_files_dimer_distortion(self):
        # Test with Dimer distortion
        sorted_distances = np.sort(self.V_Cd_struc.distance_matrix.flatten())
        d_min = 0.8 * sorted_distances[len(self.V_Cd_struc) + 20]
        dist = input.Distortions(
            defect_entries=[self.V_Cd_entry_neutral],
            bond_distortions=[
                "Dimer",
            ],
            seed=42,
            stdev=0.25,
            d_min=d_min,
        )
        with patch("builtins.print") as mock_print:
            dist.write_vasp_files()
        print(mock_print.call_args_list)  # for debugging
        # check expected info printing:
        mock_print.assert_any_call(
            "Applying ShakeNBreak...",
            "Will apply the following bond distortions:",
            "['Dimer'].",
            "Then, will rattle with a std dev of 0.25 Angstrom \n",
        )
        V_Cd_dimer_POSCAR = Structure.from_file("v_Cd_Td_Te2.83_0/Dimer/POSCAR")
        # to update dimer structure (last change was switch to ``get_dimer_bond_length`` default):
        # V_Cd_dimer_POSCAR.to(
        #     fmt="POSCAR",
        #     filename=os.path.join(self.VASP_CDTE_DATA_DIR, "CdTe_V_Cd_Dimer_Rattled_0pt25_POSCAR"),
        # )
        assert V_Cd_dimer_POSCAR == self.V_Cd_dimer_struc_0pt25_rattled
        self._check_dimer_length(V_Cd_dimer_POSCAR, ["Te"], "2.76 A")

        # test default generation of Dimer:
        self.tearDown()
        dist = input.Distortions(
            defect_entries=[self.V_Cd_entry_neutral],
            seed=42,
            stdev=0.25,
            d_min=d_min,
        )
        dist.write_vasp_files()
        V_Cd_dimer_POSCAR = Structure.from_file("v_Cd_Td_Te2.83_0/Dimer/POSCAR")
        assert V_Cd_dimer_POSCAR == self.V_Cd_dimer_struc_0pt25_rattled
        self._check_dimer_length(V_Cd_dimer_POSCAR, ["Te"], "2.76 A")

        # test no dimer generation with explicit distortions list
        self.tearDown()
        dist = input.Distortions(
            defect_entries=[self.V_Cd_entry_neutral],
            bond_distortions=[-0.5, 0.5],
        )
        dist.write_vasp_files()
        assert not os.path.exists("v_Cd_Td_Te2.83_0/Dimer")
        assert os.path.exists("v_Cd_Td_Te2.83_0/Bond_Distortion_-50.0%")

        # test V_Te dimer
        self.tearDown()
        dist = input.Distortions(
            defect_entries=self.cdte_defects["vac_2_Te"],
        )
        dist.write_vasp_files()
        assert os.path.exists("v_Te_Td_Cd2.83_0/Dimer")
        assert os.path.exists("v_Te_Td_Cd2.83_0/Bond_Distortion_-50.0%")

        generated_dimer_supercell = Structure.from_file("v_Te_Td_Cd2.83_0/Dimer/POSCAR")
        self._check_dimer_length(generated_dimer_supercell, ["Cd"], "2.88 A")

    def test_write_vasp_files_from_doped_defect_gen(self):
        """Test Distortions() class with (new) doped DefectsGenerator input."""
        dist = input.Distortions(
            self.cdte_doped_reduced_defect_gen,
            stdev=0.25,  # old default
            seed=42,  # old default
        )
        with patch("builtins.print") as mock_print, warnings.catch_warnings(record=True) as w:
            _, _distortion_metadata = dist.write_vasp_files(user_incar_settings={"IVDW": 12})
        print(mock_print.call_args_list)  # for debugging

        # check if expected folders were created:
        for key in self.cdte_doped_reduced_defect_gen:
            assert os.path.exists(f"{key}")
            assert os.path.exists(f"{key}/Unperturbed")
            assert os.path.exists(f"{key}/Unperturbed/POSCAR")
            assert os.path.exists(f"{key}/Unperturbed/KPOINTS")
            if _potcars_available():
                assert os.path.exists(f"{key}/Unperturbed/INCAR")
                assert os.path.exists(f"{key}/Unperturbed/POTCAR")

        # check expected info printing:
        mock_print.assert_any_call(
            "Applying ShakeNBreak...",
            "Will apply the following bond distortions:",
            "['-0.6', '-0.5', '-0.4', '-0.3', '-0.2', '-0.1', '0.0', '0.1', '0.2', '0.3', '0.4', '0.5', "
            "'0.6', 'Dimer (for vacancies)'].",
            "Then, will rattle with a std dev of 0.25 Angstrom \n",
        )
        mock_print.assert_any_call("\033[1m" + "\nDefect: v_Cd" + "\033[0m")  # bold print
        mock_print.assert_any_call(
            "\033[1m" + "Number of missing electrons in neutral state: 2" + "\033[0m"
        )
        mock_print.assert_any_call("\nDefect v_Cd in charge state: -2. Number of distorted neighbours: 0")
        mock_print.assert_any_call("\nDefect v_Cd in charge state: -1. Number of distorted neighbours: 1")
        mock_print.assert_any_call("\nDefect v_Cd in charge state: 0. Number of distorted neighbours: 2")
        # test correct distorted neighbours based on oxidation states:
        mock_print.assert_any_call("\nDefect v_Te in charge state: -1. Number of distorted neighbours: 3")
        mock_print.assert_any_call("\nDefect Cd_Te in charge state: +4. Number of distorted neighbours: 0")
        mock_print.assert_any_call("\nDefect Te_Cd in charge state: +1. Number of distorted neighbours: 3")
        mock_print.assert_any_call(
            "\nDefect Cd_i_C3v in charge state: 0. Number of distorted neighbours: 2"
        )
        mock_print.assert_any_call(
            "\nDefect Te_i_Td_Te2.83 in charge state: -2. Number of distorted neighbours: 0"
        )

        # check if correct files were created:
        V_Cd_Bond_Distortion_folder = "v_Cd_0/Bond_Distortion_-50.0%"
        assert os.path.exists(V_Cd_Bond_Distortion_folder)
        V_Cd_POSCAR = Poscar.from_file(f"{V_Cd_Bond_Distortion_folder}/POSCAR")
        assert len(V_Cd_POSCAR.site_symbols) == len(set(V_Cd_POSCAR.site_symbols))  # no duplicates
        assert V_Cd_POSCAR.comment == "-50.0% N(Distort)=2 ~[0.5,0.5,0.5]"  # closest to middle  # default
        kpoints = Kpoints.from_file(f"{V_Cd_Bond_Distortion_folder}/KPOINTS")
        assert kpoints.kpts == [(1, 1, 1)]

        if _potcars_available():
            assert self.V_Cd_INCAR != Incar.from_file(f"{V_Cd_Bond_Distortion_folder}/INCAR")
            kwarged_INCAR = self.V_Cd_INCAR.copy()
            kwarged_INCAR.update({"IVDW": 12})
            assert kwarged_INCAR == Incar.from_file(f"{V_Cd_Bond_Distortion_folder}/INCAR")

            # check if POTCARs have been written:
            potcar = Potcar.from_file(f"{V_Cd_Bond_Distortion_folder}/POTCAR")
            assert set(potcar.as_dict()["symbols"]) == {
                input.default_potcar_dict["POTCAR"][el_symbol]
                for el_symbol in V_Cd_POSCAR.structure.symbol_set
            }
        else:  # test POTCAR warning
            assert any(
                "POTCAR directory not set up with pymatgen" in str(warning.message) for warning in w
            )

        Int_Cd_2_0_Bond_Distortion_folder = "Cd_i_C3v_0/Bond_Distortion_-60.0%"
        assert os.path.exists(Int_Cd_2_0_Bond_Distortion_folder)
        Int_Cd_2_POSCAR = Poscar.from_file(f"{Int_Cd_2_0_Bond_Distortion_folder}/POSCAR")
        assert len(Int_Cd_2_POSCAR.site_symbols) == len(set(Int_Cd_2_POSCAR.site_symbols))  # no duplicates
        assert Int_Cd_2_POSCAR.comment == "-60.0% N(Distort)=2 ~[0.3,0.4,0.4]"  # closest to middle
        kpoints = Kpoints.from_file(f"{Int_Cd_2_0_Bond_Distortion_folder}/KPOINTS")
        assert kpoints.kpts == [(1, 1, 1)]

        if _potcars_available():
            kwarged_INCAR = self.V_Cd_INCAR.copy()
            Int_Cd_2_INCAR = Incar.from_file(f"{Int_Cd_2_0_Bond_Distortion_folder}/INCAR")
            assert kwarged_INCAR != Int_Cd_2_INCAR

            kwarged_INCAR.update({"IVDW": 12})
            assert kwarged_INCAR == Int_Cd_2_INCAR

            # check if POTCARs have been written:
            potcar = Potcar.from_file(f"{Int_Cd_2_0_Bond_Distortion_folder}/POTCAR")
            assert set(potcar.as_dict()["symbols"]) == {
                input.default_potcar_dict["POTCAR"][el_symbol]
                for el_symbol in V_Cd_POSCAR.structure.symbol_set
            }

    def _check_distortions_centred_on_defect(self, dist, true_frac_coords=None):
        """
        Check that -40% bond distortions (with no rattling) from ``dist`` are centred on the true defect
        site (``true_frac_coords[name]``, or ``sc_defect_frac_coords`` if not given), and that the
        metadata site / distorted atom indices match the sorted structure (as written to VASP files and
        parsed by SnB).
        """
        distorted, metadata = dist.apply_distortions(verbose=False)
        for name, defect_dict in distorted.items():
            true_fc = (true_frac_coords or {}).get(name, dist.defects_dict[name][0].sc_defect_frac_coords)
            defect_md = metadata["defects"][name]
            for charge, charge_dict in defect_dict["charges"].items():
                unperturbed = charge_dict["structures"]["Unperturbed"]
                sorted_unperturbed = unperturbed.get_sorted_structure()

                def dist_from_defect(struct, idx, true_fc=true_fc):
                    return struct.lattice.get_all_distances(true_fc, struct[idx].frac_coords)[0][0]

                assert (
                    unperturbed.lattice.get_all_distances(true_fc, defect_md["unique_site"])[0][0] < 0.01
                )
                if (site_idx := defect_md.get("defect_site_index")) is not None:  # not for vacancies
                    assert dist_from_defect(sorted_unperturbed, site_idx) < 0.01
                if distorted_struct := charge_dict["structures"]["distortions"].get(
                    "Bond_Distortion_-40.0%"
                ):
                    moved = [
                        i for i, s in enumerate(distorted_struct) if s.distance(unperturbed[i]) > 1e-3
                    ]
                    assert moved  # no rattling (stdev=0), so only the distorted NNs move
                    assert all(dist_from_defect(unperturbed, i) < 3 for i in moved)  # NNs ~2.7-2.8 Å away
                    md_atom_idxs = [i for i, _el in defect_md["charges"][charge]["distorted_atoms"]]
                    assert len(md_atom_idxs) == len(moved)
                    assert all(dist_from_defect(sorted_unperturbed, i) < 3 for i in md_atom_idxs)

    def test_defect_gen_distortions_centred_on_defect(self):
        """
        Test that bond distortions of ``DefectsGenerator`` defects are centred on the (true) defect site,
        despite their ``Defect`` objects being primitive-cell (so ``defect_site_index`` doesn't match the
        supercell).
        """
        dist = input.Distortions(self.cdte_doped_reduced_defect_gen, bond_distortions=[-0.4], stdev=0)
        self._check_distortions_centred_on_defect(dist)

    def test_nearest_site_missing_element(self):
        """A mismatched defect supercell must not silently select site zero."""
        with pytest.raises(ValueError, match="No Zn sites found"):
            input._get_nearest_site_index(self.CdTe_bulk_struc, [0, 0, 0], "Zn")

    def test_identify_defect_averaged_bulk_oxi_states(self):
        """
        Test that mixed-valence bulk oxidation states are averaged per element and rounded (with a
        warning) for the defect oxidation state, without modifying the input bulk.
        """
        bulk = self.CdTe_bulk_struc.copy()  # decorate with mixed Cd3+ / Cd1+ (average Cd2+):
        bulk.add_oxidation_state_by_site(
            [-2 if s.specie.symbol == "Te" else 3 - 2 * (i % 2) for i, s in enumerate(bulk)]
        )
        v_cd = Structure.from_file(os.path.join(self.VASP_CDTE_DATA_DIR, "CdTe_V_Cd_POSCAR"))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            defect = input.identify_defect(v_cd, bulk)
        assert defect.oxi_state == -2  # vacated site is Cd3+, but averaged to Cd2+
        assert any("averaged and rounded per element (Cd: [1, 3] -> +2)" in str(i.message) for i in w)
        assert bulk[0].specie.oxi_state == 3  # input not modified

        v_te = bulk.copy()  # no warning for defects whose oxidation state doesn't use the averaged values:
        v_te.remove_sites([32])
        cd_i = Structure.from_file(os.path.join(self.VASP_CDTE_DATA_DIR, "CdTe_Int_Cd_2_POSCAR"))
        for defect_struct in [v_te, cd_i]:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                assert input.identify_defect(defect_struct, bulk).oxi_state == 2
            assert not any("averaged and rounded" in str(i.message) for i in w)

    def test_identify_defect_index_0_for_displaced_substitution(self):
        """
        Test that ``defect_index`` (including 0) works for a substituent displaced from its bulk site.
        """
        defect_struct = self.CdTe_bulk_struc.copy()
        defect_struct.replace(0, "Zn")
        defect_struct.translate_sites([0], [0.01, 0, 0])  # ~0.07 Å from the Cd site
        defect = input.identify_defect(defect_struct, self.CdTe_bulk_struc, defect_index=0)
        assert defect.name == "Zn_Cd"
        assert np.allclose(defect.site.frac_coords, self.CdTe_bulk_struc[0].frac_coords)

    def test_distortions_non_diagonal_sc_without_sc_defect_frac_coords(self):
        """
        Test defect site determination and bond distortions for ``DefectEntry``s without
        ``sc_defect_frac_coords``, in a non-diagonal supercell (where the reference bulk supercell for
        site-matching must match the defect supercell basis).
        """
        bulk = self.CdTe_bulk_struc * [[1, 1, 0], [0, 1, 0], [0, 0, 1]]  # sheared; non-diagonal supercell
        bulk.sort(reverse=True)  # unsorted (Te, Cd) order, so atom indices differ in the sorted structure
        for edit in [  # Cd_Te, Te_Cd and v_Te (sites 0 and 32 are Te and Cd)
            lambda s: s.replace(0, "Cd"),
            lambda s: s.replace(32, "Te"),
            lambda s: s.remove_sites([0]),
        ]:
            defect_struct = bulk.copy()
            edit(defect_struct)
            defect = input.identify_defect(defect_struct, bulk)
            defect_entry = input._get_defect_entry_from_defect(defect, 0)
            defect_entry.sc_defect_frac_coords = None
            dist = input.Distortions([defect_entry], bond_distortions=[-0.4], stdev=0)
            true_frac_coords = {next(iter(dist.defects_dict)): defect.site.frac_coords}
            self._check_distortions_centred_on_defect(dist, true_frac_coords)

    def test_identify_defect_user_specified_site(self):
        """
        Test ``identify_defect`` with a user-specified ``defect_index`` of 0 (previously ignored), and with
        ``defect_index`` / ``defect_coords`` for a substituent displaced from its bulk site (e.g. in a
        relaxed or rattled structure; previously crashed).
        """
        v_cd = self.CdTe_bulk_struc.copy()
        v_cd.remove_sites([5])  # auto site-matching gives site 5, so site 0 must come from defect_index
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            defect = input.identify_defect(v_cd, self.CdTe_bulk_struc, defect_index=0)
        assert np.allclose(defect.site.frac_coords, self.CdTe_bulk_struc[0].frac_coords)
        assert any("specified defect index 0" in str(i.message) for i in w)

        zn_cd = self.CdTe_bulk_struc.copy()
        zn_cd.replace(1, "Zn")
        zn_cd.translate_sites([1], [0.01, 0, 0])  # ~0.07 Å from the Cd site
        for kwargs in [{"defect_index": 1}, {"defect_coords": zn_cd[1].frac_coords}]:
            defect = input.identify_defect(zn_cd, self.CdTe_bulk_struc, **kwargs)
            assert defect.name == "Zn_Cd"
            assert np.allclose(defect.site.frac_coords, self.CdTe_bulk_struc[1].frac_coords)

    def test_identify_defect_both_coords_and_index(self):
        """
        Test ``identify_defect`` with both ``defect_coords`` and ``defect_index`` (differing from the
        auto-matched site), which previously crashed.
        """
        v_cd = self.CdTe_bulk_struc.copy()
        v_cd.remove_sites([5])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            defect = input.identify_defect(
                v_cd, self.CdTe_bulk_struc, defect_coords=[0, 0, 0], defect_index=1
            )
        assert np.allclose(defect.site.frac_coords, self.CdTe_bulk_struc[1].frac_coords)  # index used
        assert any("Both defect_coords and defect_index were provided" in str(i.message) for i in w)
        assert any("specified defect index 1" in str(i.message) for i in w)

    def test_identify_defect_user_oxi_state(self):
        """Test that a user-specified ``oxi_state`` is used for the ``identify_defect`` ``Defect``."""
        defect = input.identify_defect(self.V_Cd_struc, self.CdTe_bulk_struc, oxi_state=-1)
        assert defect.oxi_state == -1  # previously replaced by "Undetermined"
        assert defect.get_charge_states(padding=0) == [-1, 0]

    def test_identify_defect_input_bulk_not_modified(self):
        """Test that ``identify_defect`` doesn't add oxidation states to the input bulk structure."""
        bulk = self.CdTe_bulk_struc.copy()
        assert input.identify_defect(self.V_Cd_struc, bulk).oxi_state == -2
        assert {site.species_string for site in bulk} == {"Cd", "Te"}

    def test_identify_defect_decorated_structures(self):
        """
        Test auto site-matching in ``identify_defect`` for bulk and/or defect structures decorated with
        fractional oxidation states (e.g. Fe2.67+ in Fe3O4) or spin (e.g. 'Cd2+,spin=0'), which previously
        failed.
        """
        fe3o4 = self.Fe3O4_defect_entry.structure.copy()  # undecorated
        v_fe = fe3o4.copy()
        v_fe.remove_sites([0])
        decorated_fe3o4, decorated_v_fe = fe3o4.copy(), v_fe.copy()
        decorated_fe3o4.add_oxidation_state_by_guess()  # Fe2.67+
        decorated_v_fe.add_oxidation_state_by_guess()

        spin_bulk, spin_v_cd = self.CdTe_bulk_struc.copy(), self.V_Cd_struc.copy()
        for struct in [spin_bulk, spin_v_cd]:
            struct.replace_species({"Cd": Species("Cd", 2, spin=0), "Te": Species("Te", -2)})

        for defect_struct, bulk_struct, name, frac_coords in [
            (v_fe, decorated_fe3o4, "v_Fe", fe3o4[0].frac_coords),
            (decorated_v_fe, fe3o4, "v_Fe", fe3o4[0].frac_coords),
            (self.V_Cd_struc, spin_bulk, "v_Cd", [0, 0, 0]),
            (spin_v_cd, self.CdTe_bulk_struc, "v_Cd", [0, 0, 0]),
        ]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                defect = input.identify_defect(defect_struct, bulk_struct)
            assert defect.name == name
            assert np.allclose(defect.site.frac_coords, frac_coords)

    def _check_agsbte2_files(self, folder_name, mock_print, w, charge_state=-2):
        # check if expected folders were created:
        assert os.path.exists(f"{folder_name}")
        if charge_state == -2:
            folder_list = ["Rattled", "Unperturbed"]
        else:
            folder_list = [
                "Unperturbed",
                "Bond_Distortion_-50.0%",
                "Bond_Distortion_20.0%",
            ]  # just check sub-sample

        for i in folder_list:
            assert os.path.exists(f"{folder_name}/{i}")
            assert os.path.exists(f"{folder_name}/{i}/POSCAR")
            assert os.path.exists(f"{folder_name}/{i}/KPOINTS")
            if _potcars_available():
                assert os.path.exists(f"{folder_name}/{i}/INCAR")
                assert os.path.exists(f"{folder_name}/{i}/POTCAR")

        # check expected info printing:
        mock_print.assert_any_call(
            "Applying ShakeNBreak...",
            "Will apply the following bond distortions:",
            "['-0.6', '-0.5', '-0.4', '-0.3', '-0.2', '-0.1', '0.0', '0.1', '0.2', '0.3', '0.4', '0.5', "
            "'0.6', 'Dimer (for vacancies)'].",
            "Then, will rattle with a std dev of 0.29 Angstrom \n",
        )
        defect_wout_charge = folder_name.rsplit("_", 1)[0]
        mock_print.assert_any_call("\033[1m" + f"\nDefect: {defect_wout_charge}" + "\033[0m")  # bold print
        mock_print.assert_any_call(
            "\033[1m" + "Number of missing electrons in neutral state: 2" + "\033[0m"
        )
        mock_print.assert_any_call(
            f"\nDefect {defect_wout_charge} in charge state: {int(charge_state)}. Number of distorted "
            f"neighbours: {int(2 + charge_state)}"
        )

        # check if correct files were created:
        distortion_folder = "Rattled" if charge_state == -2 else "Unperturbed"
        poscar = Poscar.from_file(f"{folder_name}/{distortion_folder}/POSCAR")
        assert (
            poscar.comment == f"{distortion_folder} N(Distort)={int(2 + charge_state)} ~[0.5,0.9,0.6]"
        )  # closest to middle default

        # check correct element ordering in POSCAR:
        assert len(poscar.site_symbols) == len(set(poscar.site_symbols))  # no duplicates

        kpoints = Kpoints.from_file(f"{folder_name}/{distortion_folder}/KPOINTS")
        assert kpoints.kpts == [(1, 1, 1)]

        if _potcars_available():
            # check if POTCARs have been written:
            potcar = Potcar.from_file(f"{folder_name}/{distortion_folder}/POTCAR")
            assert set(potcar.as_dict()["symbols"]) == {
                input.default_potcar_dict["POTCAR"][el_symbol] for el_symbol in poscar.structure.symbol_set
            }
        else:  # test POTCAR warning
            assert any(
                "POTCAR directory not set up with pymatgen" in str(warning.message) for warning in w
            )

    def test_write_vasp_files_from_doped_defect_entry(self):
        """
        Test Distortions() class with (new) doped DefectEntry input.
        If the DefectEntry.name attribute is set, then this should be
        used as the folder name for the defect.
        """
        dist = input.Distortions(
            self.Ag_Sb_AgSbTe2_m2_defect_entry,
        )
        with patch("builtins.print") as mock_print, warnings.catch_warnings(record=True) as w:
            _, _distortion_metadata = dist.write_vasp_files(
                user_incar_settings={"IVDW": 12},
                verbose=True,
            )
        print(mock_print.call_args_list)  # for debugging

        self._check_agsbte2_files(self.Ag_Sb_AgSbTe2_m2_defect_entry.name, mock_print, w)

    def test_write_vasp_files_from_doped_defect_entry_wout_name(self):
        """
        Test Distortions() class with (new) doped DefectEntry input.
        Here the DefectEntry.name attribute is not set (e.g. manual
        DefectEntry generation from the user), and so the doped
        defect name is regenerated.
        """
        defect_entry = copy.deepcopy(self.Ag_Sb_AgSbTe2_m2_defect_entry)
        delattr(defect_entry, "name")
        dist = input.Distortions(
            defect_entry,
        )
        with patch("builtins.print") as mock_print, warnings.catch_warnings(record=True) as w:
            _, _distortion_metadata = dist.write_vasp_files()
        print(mock_print.call_args_list)  # for debugging

        self._check_agsbte2_files("Ag_Sb_-2", mock_print, w)

    def test_write_vasp_files_from_doped_defect_entry_list(self):
        """
        Test Distortions() class with input of doped DefectEntry list.
        Here the DefectEntry.name attributes are set in all cases, so
        these should be used as the folder names for the defects.

        Note that here we test all name attributes set for DefectEntry
        list, the next test ("w_incomplete_names") tests with only some
        name attributes set, and then `test_write_vasp_files_from_list`
        tests no name attributes set.
        """
        Ag_Sb_AgSbTe2_neutral_defect_entry = copy.deepcopy(self.Ag_Sb_AgSbTe2_m2_defect_entry)
        Ag_Sb_AgSbTe2_neutral_defect_entry.charge_state = 0
        Ag_Sb_AgSbTe2_neutral_defect_entry.name = (
            Ag_Sb_AgSbTe2_neutral_defect_entry.name.rsplit("_", 1)[0] + "_0"
        )

        dist = input.Distortions(
            [self.Ag_Sb_AgSbTe2_m2_defect_entry, Ag_Sb_AgSbTe2_neutral_defect_entry],
        )
        with patch("builtins.print") as mock_print, warnings.catch_warnings(record=True) as w:
            _, _distortion_metadata = dist.write_vasp_files(
                user_incar_settings={"IVDW": 12},
                verbose=True,
            )
        print(mock_print.call_args_list)  # for debugging

        self._check_agsbte2_files(self.Ag_Sb_AgSbTe2_m2_defect_entry.name, mock_print, w, charge_state=-2)
        self._check_agsbte2_files(Ag_Sb_AgSbTe2_neutral_defect_entry.name, mock_print, w, charge_state=0)

    def test_write_vasp_files_from_doped_defect_entry_list_w_incomplete_names(self):
        """
        Test Distortions() class with input of doped DefectEntry list.
        Here the DefectEntry.name attributes are not set in all cases, so
        the doped defect names are regenerated and used as folder names.
        """
        Ag_Sb_AgSbTe2_neutral_defect_entry = copy.deepcopy(self.Ag_Sb_AgSbTe2_m2_defect_entry)
        Ag_Sb_AgSbTe2_neutral_defect_entry.charge_state = 0
        delattr(Ag_Sb_AgSbTe2_neutral_defect_entry, "name")

        dist = input.Distortions(
            [self.Ag_Sb_AgSbTe2_m2_defect_entry, Ag_Sb_AgSbTe2_neutral_defect_entry],
        )
        with patch("builtins.print") as mock_print, warnings.catch_warnings(record=True) as w:
            _, _distortion_metadata = dist.write_vasp_files(
                user_incar_settings={"IVDW": 12},
                verbose=True,
            )
        print(mock_print.call_args_list)  # for debugging

        # reset to doped names:
        self._check_agsbte2_files("Ag_Sb_-2", mock_print, w, charge_state=-2)
        self._check_agsbte2_files("Ag_Sb_0", mock_print, w, charge_state=0)

    def test_write_vasp_files_overwriting(self):
        """
        Test that no overwriting warnings are thrown when the defect
        folder already exists, but no SnB distortion folders in it
        (i.e. if doped defect folder already generated).
        """
        drs = DefectRelaxSet(self.Ag_Sb_AgSbTe2_m2_defect_entry)
        drs.write_all(poscar=True, rattle=False)

        assert os.path.exists(f"{self.Ag_Sb_AgSbTe2_m2_defect_entry.name}")
        assert os.path.exists(f"{self.Ag_Sb_AgSbTe2_m2_defect_entry.name}/vasp_std")
        assert os.path.exists(f"{self.Ag_Sb_AgSbTe2_m2_defect_entry.name}/vasp_std/POSCAR")
        assert os.path.exists(f"{self.Ag_Sb_AgSbTe2_m2_defect_entry.name}/vasp_std/KPOINTS")
        assert os.path.exists(f"{self.Ag_Sb_AgSbTe2_m2_defect_entry.name}/vasp_ncl")
        assert os.path.exists(f"{self.Ag_Sb_AgSbTe2_m2_defect_entry.name}/vasp_nkred_std")

        dist = input.Distortions(self.Ag_Sb_AgSbTe2_m2_defect_entry)
        with patch("builtins.print") as mock_print, warnings.catch_warnings(record=True) as w:
            _, _distortion_metadata = dist.write_vasp_files(
                user_incar_settings={"IVDW": 12},
                verbose=True,
            )
        print(mock_print.call_args_list)  # for debugging

        assert len([warning for warning in w if "reviously-generated" in str(warning.message)]) == 0
        self._check_agsbte2_files(self.Ag_Sb_AgSbTe2_m2_defect_entry.name, mock_print, w, charge_state=-2)

    def _compare_dist_dicts(self, generated_dist_dict, test_dist_dict, defect_name, snb_name):
        """
        Convenience test function to compare two distortion dictionaries.

        Avoids using ``assertDictEqual`` as this can be sensitive to tiny
        rounding differences between Linux and MacOS.
        """
        print(f"Comparing {defect_name}, {snb_name}")
        for k, v in generated_dist_dict[defect_name].items():
            if k != "charges":
                print(f"Comparing {k}")
                assert v == test_dist_dict[snb_name][k]
            else:
                for charge, charge_dict in v.items():
                    print(f"Comparing charge {charge}")
                    structures = charge_dict["structures"]
                    assert (
                        structures["Unperturbed"]
                        == test_dist_dict[snb_name]["charges"][charge]["structures"]["Unperturbed"]
                    )

                    for distortion, structure in structures["distortions"].items():
                        assert (
                            structure
                            == test_dist_dict[snb_name]["charges"][charge]["structures"]["distortions"][
                                distortion
                            ]
                        )

    def test_write_vasp_files_from_doped_dict(self):
        """Test Distortions() class with doped dict input."""
        # Test normal behaviour
        vacancies = {
            "vacancies": [
                self.cdte_doped_defect_dict["vacancies"][0],
                self.cdte_doped_defect_dict["vacancies"][1],
            ],
            "bulk": self.cdte_doped_defect_dict["bulk"],
        }
        with patch("builtins.print") as mock_print:
            dist = input.Distortions(vacancies)
        print(mock_print.call_args_list)  # for debugging
        mock_print.assert_any_call(
            "Oxidation states were not explicitly set, thus have been guessed as "
            "{'Cd': 2, 'Te': -2}. If this is unreasonable you should manually set "
            "oxidation_states"
        )
        pmg_defects = {
            "vac_1_Cd": self.cdte_defects["vac_1_Cd"],
            "vac_2_Te": self.cdte_defects["vac_2_Te"],  # same original names
        }
        assert list(dist.defects_dict.keys()) == list(pmg_defects.keys())
        for defect_entry_key in dist.defects_dict:
            assert all(
                dist.defects_dict[defect_entry_key][i].sc_entry
                == pmg_defects[defect_entry_key][i].sc_entry
                for i in range(len(pmg_defects[defect_entry_key]))
            )
            assert all(
                dist.defects_dict[defect_entry_key][i].defect == pmg_defects[defect_entry_key][i].defect
                for i in range(len(pmg_defects[defect_entry_key]))
            )
            assert all(
                np.isclose(
                    dist.defects_dict[defect_entry_key][i].sc_defect_frac_coords,
                    pmg_defects[defect_entry_key][i].sc_defect_frac_coords,
                ).all()
                for i in range(len(pmg_defects[defect_entry_key]))
            )

        # Test distortion generation
        for defect_dict in vacancies["vacancies"]:
            defect_dict["charges"] = [0]
        with patch("builtins.print") as mock_print:
            dist = input.Distortions(
                vacancies,
                bond_distortions=[
                    -0.3,
                ],
                seed=42,
                stdev=0.25,
            )
            dist_defects_dict, _dist_metadata = dist.write_vasp_files()
        print(mock_print.call_args_list)  # for debugging
        mock_print.assert_any_call(
            "Applying ShakeNBreak...",
            "Will apply the following bond distortions:",
            "['-0.3'].",
            "Then, will rattle with a std dev of 0.25 Angstrom \n",
        )
        mock_print.assert_any_call("\033[1m" + "\nDefect: vac_1_Cd" + "\033[0m")  # bold print
        mock_print.assert_any_call(
            "\033[1m" + "Number of missing electrons in neutral state: 2" + "\033[0m"
        )
        mock_print.assert_any_call("\033[1m" + "\nDefect: vac_2_Te" + "\033[0m")  # bold print
        mock_print.assert_any_call("\033[1m" + "Number of extra electrons in neutral state: 2" + "\033[0m")

        doped_dict_metadata = loadfn("distortion_metadata.json")
        # # to update test files:
        # dist_metadata = copy.deepcopy(doped_dict_metadata)
        # for defect_name in ["vac_1_Cd", "vac_2_Te"]:
        #     snb_name = list(self.new_full_names_old_names_CdTe.keys())[
        #         list(self.new_full_names_old_names_CdTe.values()).index(defect_name)
        #     ]
        #     dist_metadata["defects"][snb_name] = doped_dict_metadata["defects"][defect_name]
        #     dist_metadata["defects"].pop(defect_name)
        # dumpfn(dist_metadata, f"{self.VASP_CDTE_DATA_DIR}/vacancies_dist_metadata.json")

        vacancies_dist_metadata = loadfn(f"{self.VASP_CDTE_DATA_DIR}/vacancies_dist_metadata.json")
        assert doped_dict_metadata != vacancies_dist_metadata  # new vs old names
        assert (
            doped_dict_metadata["distortion_parameters"]
            == vacancies_dist_metadata["distortion_parameters"]
        )

        dumpfn(dist_defects_dict, "distorted_defects_dict.json")
        test_dist_dict = loadfn(f"{self.VASP_CDTE_DATA_DIR}/vacancies_dist_defect_dict.json")
        doped_dist_defects_dict = loadfn("distorted_defects_dict.json")

        for defect_name in ["vac_1_Cd", "vac_2_Te"]:
            assert os.path.exists(f"{defect_name}_0/Bond_Distortion_-30.0%/POSCAR")
            # get key for value = defect_name in self.new_names_dict
            snb_name = list(self.new_full_names_old_names_CdTe.keys())[
                list(self.new_full_names_old_names_CdTe.values()).index(defect_name)
            ]
            assert (
                doped_dict_metadata["defects"][defect_name] == vacancies_dist_metadata["defects"][snb_name]
            )
            self._compare_dist_dicts(doped_dist_defects_dict, test_dist_dict, defect_name, snb_name)

        # Test error if missing bulk entry
        vacancies = {
            "vacancies": [
                self.cdte_doped_defect_dict["vacancies"][0],
                self.cdte_doped_defect_dict["vacancies"][1],
            ],
        }
        with pytest.raises(ValueError) as e:
            dist = input.Distortions(vacancies)
        assert (
            str(e.value)
            in "Input `defect_entries` dict matches `doped`/`PyCDT` format, but no 'bulk' entry present."
            " Please try again providing a `bulk` entry in `defect_entries`."
        )

    def test_write_vasp_files_from_list(self):
        """
        Test Distortion() class with DefectEntry list input.
        Here, the DefectEntry.name attributes are not set, and
        so the doped defect names are regenerated.
        """
        # Test normal behaviour
        with patch("builtins.print") as mock_print:
            dist = input.Distortions(self.cdte_defect_list)
            dist.write_vasp_files()
        print(mock_print.call_args_list)  # for debugging
        mock_print.assert_any_call(
            "Oxidation states were not explicitly set, thus have been guessed as "
            "{'Cd': 2, 'Te': -2}. If this is unreasonable you should manually set "
            "oxidation_states"
        )
        pmg_defects = {
            new_key: self.cdte_defects[old_key]
            for new_key, old_key in self.new_full_names_old_names_CdTe.items()
        }
        # self.assertDictEqual(dist.defects_dict, pmg_defects)  # order of list of DefectEntries varies
        # so we compare each DefectEntry (with same charge)
        for key, defect_list in pmg_defects.items():
            for c in defect_list[0].defect.get_charge_states():
                assert next(i.defect for i in dist.defects_dict[key] if i.charge_state == c) == next(
                    i.defect for i in pmg_defects[key] if i.charge_state == c
                )

        # check if expected folders were created:
        assert not set(self.cdte_defect_folders_old_names).issubset(set(os.listdir()))  # new pmg names

        # check expected info printing:
        mock_print.assert_any_call(
            "Applying ShakeNBreak...",
            "Will apply the following bond distortions:",
            "['-0.6', '-0.5', '-0.4', '-0.3', '-0.2', '-0.1', '0.0', '0.1', '0.2', '0.3', '0.4', "
            "'0.5', '0.6', 'Dimer (for vacancies)'].",
            "Then, will rattle with a std dev of 0.28 Angstrom \n",  # default stdev
        )
        mock_print.assert_any_call(
            "\033[1m" + "\nDefect: v_Cd_Td_Te2.83" + "\033[0m"  # generates full defect names now
        )  # bold print
        mock_print.assert_any_call(
            "\033[1m" + "Number of missing electrons in neutral state: 2" + "\033[0m"
        )
        mock_print.assert_any_call(
            "\nDefect v_Cd_Td_Te2.83 in charge state: -2. Number of distorted neighbours: 0"
        )
        mock_print.assert_any_call(
            "\nDefect v_Cd_Td_Te2.83 in charge state: -1. Number of distorted neighbours: 1"
        )
        mock_print.assert_any_call(
            "\nDefect v_Cd_Td_Te2.83 in charge state: 0. Number of distorted neighbours: 2"
        )
        # test correct distorted neighbours based on oxidation states:
        mock_print.assert_any_call(
            "\nDefect v_Te_Td_Cd2.83 in charge state: -2. Number of distorted neighbours: 4"
        )
        mock_print.assert_any_call(
            "\nDefect Cd_Te_Td_Cd2.83 in charge state: -2. Number of distorted neighbours: 2"
        )
        mock_print.assert_any_call(
            "\nDefect Te_Cd_Td_Te2.83 in charge state: -2. Number of distorted neighbours: 2"
        )
        mock_print.assert_any_call(
            "\nDefect Cd_i_C3v_Cd2.71 in charge state: 0. Number of distorted neighbours: 2"
        )
        mock_print.assert_any_call(
            "\nDefect Cd_i_Td_Cd2.83 in charge state: 0. Number of distorted neighbours: 2"
        )
        mock_print.assert_any_call(
            "\nDefect Cd_i_Td_Te2.83 in charge state: 0. Number of distorted neighbours: 2"
        )
        mock_print.assert_any_call(
            "\nDefect Te_i_C3v_Cd2.71 in charge state: 0. Number of distorted neighbours: 2"
        )
        mock_print.assert_any_call(
            "\nDefect Te_i_Td_Cd2.83 in charge state: 0. Number of distorted neighbours: 2"
        )
        mock_print.assert_any_call(
            "\nDefect Te_i_Td_Te2.83 in charge state: 0. Number of distorted neighbours: 2"
        )

        # check if correct files were created:
        V_Cd_Bond_Distortion_folder = "v_Cd_Td_Te2.83_0/Bond_Distortion_-50.0%"
        assert os.path.exists(V_Cd_Bond_Distortion_folder)
        V_Cd_POSCAR = Poscar.from_file(V_Cd_Bond_Distortion_folder + "/POSCAR")
        assert V_Cd_POSCAR.comment == "-50.0% N(Distort)=2 ~[0.0,0.0,0.0]"  # default
        assert len(V_Cd_POSCAR.site_symbols) == len(set(V_Cd_POSCAR.site_symbols))  # no duplicates

        assert V_Cd_POSCAR.structure != self.V_Cd_minus0pt5_struc_rattled
        # old default rattling

        Int_Cd_2_0_Bond_Distortion_folder = "Cd_i_C3v_Cd2.71_0/Bond_Distortion_-60.0%"
        assert os.path.exists(Int_Cd_2_0_Bond_Distortion_folder)
        Int_Cd_2_POSCAR = Poscar.from_file(Int_Cd_2_0_Bond_Distortion_folder + "/POSCAR")
        assert Int_Cd_2_POSCAR.comment == "-60.0% N(Distort)=2 ~[0.8,0.2,0.8]"
        assert len(Int_Cd_2_POSCAR.site_symbols) == len(set(Int_Cd_2_POSCAR.site_symbols))  # no duplicates
        assert (  # Int_Cd_2_minus0pt6_struc_rattled is with new default `stdev` & `seed`
            Int_Cd_2_POSCAR.structure == self.Int_Cd_2_minus0pt6_struc_rattled
        )
        self.tearDown()

        # Test distortion generation
        vacancies = [
            defect_entry
            for defect_entry in self.cdte_defect_list
            if "v_" in defect_entry.defect.name and defect_entry.charge_state == 0
        ]
        with patch("builtins.print") as mock_print:
            dist = input.Distortions(
                vacancies,
                bond_distortions=[
                    -0.3,
                ],
                seed=42,
                stdev=0.25,
            )
            dist_defects_dict, _dist_metadata = dist.write_vasp_files()
        print(mock_print.call_args_list)  # for debugging
        mock_print.assert_any_call(
            "Applying ShakeNBreak...",
            "Will apply the following bond distortions:",
            "['-0.3'].",
            "Then, will rattle with a std dev of 0.25 Angstrom \n",
        )
        mock_print.assert_any_call("\033[1m" + "\nDefect: v_Cd_Td_Te2.83" + "\033[0m")  # bold print
        mock_print.assert_any_call(
            "\033[1m" + "Number of missing electrons in neutral state: 2" + "\033[0m"
        )
        mock_print.assert_any_call("\033[1m" + "\nDefect: v_Te_Td_Cd2.83" + "\033[0m")  # bold print
        mock_print.assert_any_call("\033[1m" + "Number of extra electrons in neutral state: 2" + "\033[0m")
        for defect_name in ["v_Cd_Td_Te2.83", "v_Te_Td_Cd2.83"]:
            assert os.path.exists(f"{defect_name}_0/Bond_Distortion_-30.0%/POSCAR")
            assert not os.path.exists(f"{defect_name}_+1")

        metadata = loadfn(f"{self.VASP_CDTE_DATA_DIR}/vacancies_dist_metadata.json")
        assert loadfn("distortion_metadata.json") == metadata
        dumpfn(dist_defects_dict, "distorted_defects_dict.json")
        test_dist_dict = loadfn(f"{self.VASP_CDTE_DATA_DIR}/vacancies_dist_defect_dict.json")
        self._compare_dist_dicts(
            loadfn("distorted_defects_dict.json"), test_dist_dict, "v_Cd_Td_Te2.83", "v_Cd_Td_Te2.83"
        )

        # Test error if missing bulk entry
        vacancies = {
            "vacancies": [
                self.cdte_doped_defect_dict["vacancies"][0],
                self.cdte_doped_defect_dict["vacancies"][1],
            ],
        }
        with pytest.raises(ValueError) as e:
            dist = input.Distortions(vacancies)
        assert (
            "Input `defect_entries` dict matches `doped`/`PyCDT` format, but no 'bulk' entry present."
            " Please try again providing a `bulk` entry in `defect_entries`." in str(e.value)
        )

        # Test setting chargge state
        vacancies = [
            defect_entry
            for defect_entry in self.cdte_defect_list
            if "v_" in defect_entry.defect.name
            if defect_entry.charge_state == 0  # only 1 charge state
        ]
        for defect_entry in vacancies:
            defect_entry.defect.user_charges = None  # not set
        # Now we generate several defect_entries
        vacancies_entries = []
        for defect_entry in vacancies:
            defect = defect_entry.defect
            if defect.name == "v_Cd":
                vacancies_entries.extend(
                    [
                        input._get_defect_entry_from_defect(defect, charge)
                        for charge in [
                            1,
                        ]
                    ]
                )
            elif defect.name == "v_Te":
                vacancies_entries.extend(
                    [
                        input._get_defect_entry_from_defect(defect, charge)
                        for charge in [
                            1,
                            2,
                            3,
                        ]
                    ]
                )
        # test default
        dist = input.Distortions(
            vacancies_entries,
        )
        dist_defects_dict, _dist_metadata = dist.write_vasp_files()
        for defect_name in ["v_Cd_Td_Te2.83", "v_Te_Td_Cd2.83"]:
            assert os.path.exists(
                f"{defect_name}_+1/Bond_Distortion_-30.0%/POSCAR"
            )  # +1 charge state exists for both
            assert not os.path.exists(f"{defect_name}_+7")
        assert not os.path.exists("v_Cd_Td_Te2.83_+2")
        assert os.path.exists("v_Te_Td_Cd2.83_+3")
        assert not os.path.exists("v_Te_Td_Cd2.83_+4")
        self.tearDown()

    def test_write_files_absolute_output_path(self):
        """
        Test writing files to an absolute ``output_path`` (including one which doesn't exist yet), which
        previously created a stray folder tree in the current directory (and failed for non-VASP codes).
        """
        dist = input.Distortions({"vac_1_Cd": self.V_Cd_entries}, bond_distortions=[0.3], stdev=0)
        cwd_contents = set(os.listdir())
        with tempfile.TemporaryDirectory() as tmp_dir:
            for output_path in [tmp_dir, os.path.join(tmp_dir, "new_dir")]:
                dist.write_espresso_files(output_path=output_path, write_structures_only=True)
                assert os.path.exists(f"{output_path}/vac_1_Cd_0/Bond_Distortion_30.0%/espresso.pwi")
            dist.write_vasp_files(output_path=os.path.join(tmp_dir, "vasp"))
            assert os.path.exists(f"{tmp_dir}/vasp/vac_1_Cd_0/Bond_Distortion_30.0%/POSCAR")
        assert set(os.listdir()) == cwd_contents

    def test_write_espresso_files(self):
        """Test method write_espresso_files."""
        oxidation_states = {"Cd": +2, "Te": -2}
        bond_distortions = [
            0.3,
        ]

        Dist = input.Distortions(
            {"vac_1_Cd": self.V_Cd_entries},
            oxidation_states=oxidation_states,
            bond_distortions=bond_distortions,
            local_rattle=False,
            stdev=0.25,  # old default
            seed=42,  # old default
        )

        # Test `write_espresso_files` method
        for i in self.cdte_defect_folders_old_names:
            if_present_rm(i)  # remove test-generated defect folders
        pseudopotentials = {  # Your chosen pseudopotentials
            "Cd": "Cd_pbe_v1.uspp.F.UPF",
            "Te": "Te.pbe-n-rrkjus_psl.1.0.0.UPF",
        }
        _, _ = Dist.write_espresso_files(
            pseudopotentials=pseudopotentials,
        )
        assert os.path.exists("vac_1_Cd_0/Unperturbed")
        test_input = pathlib.Path(
            os.path.join(
                self.ESPRESSO_DATA_DIR,
                "vac_1_Cd_0/Bond_Distortion_30.0%/espresso.pwi",
            )
        ).read_text()
        generated_input = pathlib.Path("vac_1_Cd_0/Bond_Distortion_30.0%/espresso.pwi").read_text()
        # shutil.copyfile(  # to update test input files
        #     "vac_1_Cd_0/Bond_Distortion_30.0%/espresso.pwi",
        #     os.path.join(
        #         self.ESPRESSO_DATA_DIR,
        #         "vac_1_Cd_0/Bond_Distortion_30.0%/espresso.pwi",
        #     ),
        # )  # last change was due to removed rounding (to 4 dp) of distorted atom distances
        assert test_input == generated_input

        # Test parameter file is not written if write_structures_only = True
        for i in self.cdte_defect_folders_old_names:
            if_present_rm(i)  # remove test-generated defect folders
        _, _ = Dist.write_espresso_files(write_structures_only=True)
        test_input = pathlib.Path(
            os.path.join(
                self.ESPRESSO_DATA_DIR,
                "vac_1_Cd_0/Bond_Distortion_30.0%/espresso_structure.pwi",
            )
        ).read_text()
        generated_input = pathlib.Path("vac_1_Cd_0/Bond_Distortion_30.0%/espresso.pwi").read_text()
        # shutil.copyfile(  # to update test input files
        #     "vac_1_Cd_0/Bond_Distortion_30.0%/espresso.pwi",
        #     os.path.join(
        #         self.ESPRESSO_DATA_DIR,
        #         "vac_1_Cd_0/Bond_Distortion_30.0%/espresso_structure.pwi",
        #     ),
        # )  # last change was due to removed rounding (to 4 dp) of distorted atom distances
        assert test_input == generated_input

        # Test user defined parameters
        _, _ = Dist.write_espresso_files(
            pseudopotentials=pseudopotentials,
            input_parameters={
                "SYSTEM": {
                    "ecutwfc": 40,
                    "exx_fraction": 0.30,
                    "degauss": 0.02,
                    "input_dft": "PBE",
                    "nspin": 1,
                }
            },
        )
        test_input = pathlib.Path(
            os.path.join(
                self.ESPRESSO_DATA_DIR,
                "vac_1_Cd_0/Bond_Distortion_30.0%/espresso_user_parameters.pwi",
            )
        ).read_text()
        generated_input = pathlib.Path("vac_1_Cd_0/Bond_Distortion_30.0%/espresso.pwi").read_text()
        # shutil.copyfile(  # to update test input files
        #     "vac_1_Cd_0/Bond_Distortion_30.0%/espresso.pwi",
        #     os.path.join(
        #         self.ESPRESSO_DATA_DIR,
        #         "vac_1_Cd_0/Bond_Distortion_30.0%/espresso_user_parameters.pwi",
        #     ),
        # )  # last change was due to removed rounding (to 4 dp) of distorted atom distances
        assert test_input == generated_input

    def test_write_espresso_files_cards(self):
        """
        Test that cards in the input file (e.g. ``HUBBARD``) are written by ``write_espresso_files``, and
        kept when the positions are updated for ``write_retest_inputs`` / ``snb-regenerate``.
        """
        hubbard = "HUBBARD (ortho-atomic)\nU Cd-4d 5.0\nU Te-5p 2.0\nV Cd-4d Te-5p 1 33 0.5\n"
        dist = input.Distortions({"vac_1_Cd": self.V_Cd_entries}, bond_distortions=[0.3], stdev=0)
        with tempfile.TemporaryDirectory() as tmp_dir:
            input_file = f"{tmp_dir}/qe.in"
            pathlib.Path(input_file).write_text(
                "\n&SYSTEM\n ecutwfc = 40\n/\n&IONS\n upscale = 10\n/\nATOMIC_SPECIES\n Cd 112.4 Cd.UPF\n"
                f"{hubbard}\nATOMIC_POSITIONS alat\n Cd 0 0 0\n\nK_POINTS automatic\n 4 4 4 1 1 1\n"
            )
            dist.write_espresso_files(
                pseudopotentials={"Cd": "Cd.UPF", "Te": "Te.UPF"},
                input_file=input_file,
                output_path=tmp_dir,
            )
            defect_dir = f"{tmp_dir}/vac_1_Cd_0"
            written = pathlib.Path(f"{defect_dir}/Unperturbed/espresso.pwi").read_text()
            assert written.endswith(f"\n{hubbard}")
            assert "&HUBBARD" not in written
            assert "&ATOMIC_SPECIES" not in written
            assert written.count("K_POINTS") == written.count("ATOMIC_POSITIONS") == 1
            assert "ecutwfc          = 40\n" in written
            assert "upscale          = 10\n" in written

            distorted_file = f"{defect_dir}/Bond_Distortion_30.0%/espresso.pwi"
            os.makedirs(f"{tmp_dir}/new")
            _copy_espresso_files(
                Structure.from_ase_atoms(read(distorted_file)), f"{tmp_dir}/new", tmp_dir, "vac_1_Cd_0"
            )
            copied = pathlib.Path(f"{tmp_dir}/new/espresso.pwi").read_text()
            assert copied.endswith(f"\n{hubbard}")
            assert copied.count("ATOMIC_POSITIONS") == 1
            np.testing.assert_allclose(
                read(f"{tmp_dir}/new/espresso.pwi").positions, read(distorted_file).positions, atol=1e-6
            )

    def test_write_cp2k_files(self):
        """Test method write_cp2k_files."""
        oxidation_states = {"Cd": +2, "Te": -2}
        bond_distortions = [
            0.3,
        ]

        Dist = input.Distortions(
            {"vac_1_Cd": self.V_Cd_entries},
            oxidation_states=oxidation_states,
            bond_distortions=bond_distortions,
            local_rattle=False,
            stdev=0.25,  # old default
            seed=42,  # old default
        )
        # Test `write_cp2k_files` method
        for i in self.cdte_defect_folders_old_names:
            if_present_rm(i)  # remove test-generated defect folders
        _, _ = Dist.write_cp2k_files()
        assert os.path.exists("vac_1_Cd_0/Unperturbed")
        # Test input parameter file
        with open(
            os.path.join(
                self.CP2K_DATA_DIR,
                "vac_1_Cd_0/Bond_Distortion_30.0%/cp2k_input.inp",
            )
        ) as f:
            test_input = f.read()
        with open("vac_1_Cd_0/Bond_Distortion_30.0%/cp2k_input.inp") as f:
            generated_input = f.read()
        # shutil.copyfile(  # to update test input files (when pymatgen updates Cp2K input formats)
        #     "vac_1_Cd_0/Bond_Distortion_30.0%/cp2k_input.inp",
        #     os.path.join(
        #         self.CP2K_DATA_DIR,
        #         "vac_1_Cd_0/Bond_Distortion_30.0%/cp2k_input.inp",
        #     )
        # )  # most recent change was addition of explicit CHARGE setting (different position in input)
        assert test_input == generated_input
        # Test input structure file
        generated_input_struct = Structure.from_file("vac_1_Cd_0/Bond_Distortion_30.0%/structure.cif")
        test_input_struct = Structure.from_file(
            os.path.join(
                self.CP2K_DATA_DIR,
                "vac_1_Cd_0/Bond_Distortion_30.0%/structure.cif",
            )
        )
        generated_input_struct.remove_oxidation_states()
        assert test_input_struct == generated_input_struct

        # Test parameter file not written if write_structures_only = True
        for i in self.cdte_defect_folders_old_names:
            if_present_rm(i)  # remove test-generated defect folders
        _, _ = Dist.write_cp2k_files(write_structures_only=True)
        assert not os.path.exists("vac_1_Cd_0/Bond_Distortion_30.0%/cp2k_input.inp")
        assert os.path.exists("vac_1_Cd_0/Bond_Distortion_30.0%/structure.cif")

        # Test user defined parameters
        for i in self.cdte_defect_folders_old_names:
            if_present_rm(i)  # remove test-generated defect folders
        _, _ = Dist.write_cp2k_files(
            input_file=os.path.join(self.CP2K_DATA_DIR, "cp2k_input_mod.inp"),
        )
        with open(
            os.path.join(
                self.CP2K_DATA_DIR,
                "vac_1_Cd_0/Bond_Distortion_30.0%/cp2k_input_user_parameters.inp",
            )
        ) as f:
            test_input = f.read()
        with open("vac_1_Cd_0/Bond_Distortion_30.0%/cp2k_input.inp") as f:
            generated_input = f.read()
        # shutil.copyfile(  # to update test input files (when pymatgen updates Cp2K input formats)
        #     "vac_1_Cd_0/Bond_Distortion_30.0%/cp2k_input.inp",
        #     os.path.join(
        #         self.CP2K_DATA_DIR,
        #         "vac_1_Cd_0/Bond_Distortion_30.0%/cp2k_input_user_parameters.inp",
        #     )
        # )  # most recent change was addition of explicit CHARGE setting (different position in input)
        assert test_input == generated_input
        # The input_file option is tested through the test for `generate_all()`
        # (in `test_cli.py`)

    def test_write_distortion_metadata_uncombinable(self):
        """Test ``_write_distortion_metadata`` with old metadata files which can't be combined."""
        dist_params = {"bond_distortions": [0.3]}
        new_metadata = {
            "distortion_parameters": dist_params,
            "defects": {"v_Cd": {"charges": {0: {"distortion_parameters": dist_params}}}},
        }
        for old_metadata in [  # KeyError before / after the old file is renamed
            {"distortion_parameters": dist_params},  # no "defects"
            {  # no per-charge "distortion_parameters"
                "distortion_parameters": {"bond_distortions": [0.5]},
                "defects": {"v_Cd": {"charges": {0: {}}}},
            },
        ]:
            with tempfile.TemporaryDirectory() as tmp:
                dumpfn(old_metadata, f"{tmp}/distortion_metadata.json")
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    input._write_distortion_metadata(new_metadata, output_path=tmp)
                assert any("problem when combining old and new metadata" in str(i.message) for i in w)
                assert loadfn(f"{tmp}/distortion_metadata.json")["distortion_parameters"] == dist_params
                assert len(os.listdir(tmp)) == 2  # old file renamed

    def test_write_castep_files(self):
        """Test method write_castep_files."""
        oxidation_states = {"Cd": +2, "Te": -2}
        bond_distortions = [
            0.3,
        ]

        Dist = input.Distortions(
            {"vac_1_Cd": self.V_Cd_entries},
            oxidation_states=oxidation_states,
            bond_distortions=bond_distortions,
            stdev=0.25,  # old default
            seed=42,  # old default
        )
        # Test `write_castep_files` method, without specifing input file
        for i in self.cdte_defect_folders_old_names:
            if_present_rm(i)  # remove test-generated defect folders
        _, _ = Dist.write_castep_files()
        assert os.path.exists("vac_1_Cd_0/Unperturbed")
        # Test input parameter file
        with open(
            os.path.join(
                self.CASTEP_DATA_DIR,
                "vac_1_Cd_0/Bond_Distortion_30.0%/castep.param",
            )
        ) as f:
            test_input = f.readlines()[28:]  # only last line contains parameter (charge)
        with open("vac_1_Cd_0/Bond_Distortion_30.0%/castep.param") as f:
            generated_input = f.readlines()[28:]
        assert test_input == generated_input
        # Test input structure file
        with open(
            os.path.join(
                self.CASTEP_DATA_DIR,
                "vac_1_Cd_0/Bond_Distortion_30.0%/castep.cell",
            )
        ) as f:
            test_input_struct = f.readlines()[6:-3]  # avoid comment with file path etc
        with open("vac_1_Cd_0/Bond_Distortion_30.0%/castep.cell") as f:
            generated_input_struct = f.readlines()[6:-3]
        # shutil.copyfile(  # to update test input files
        #     "vac_1_Cd_0/Bond_Distortion_30.0%/castep.cell",
        #     os.path.join(
        #         self.CASTEP_DATA_DIR,
        #         "vac_1_Cd_0/Bond_Distortion_30.0%/castep.cell",
        #     ),
        # )  # last change was due to removed rounding (to 4 dp) of distorted atom distances
        assert test_input_struct == generated_input_struct

        # Test only structure files are written if write_structures_only = True
        for i in self.cdte_defect_folders_old_names:
            if_present_rm(i)  # remove test-generated defect folders
        _, _ = Dist.write_castep_files(write_structures_only=True)
        assert not os.path.exists("vac_1_Cd_0/Bond_Distortion_30.0%/castep.param")
        assert os.path.exists("vac_1_Cd_0/Bond_Distortion_30.0%/castep.cell")

        # Test user defined parameters
        for i in self.cdte_defect_folders_old_names:
            if_present_rm(i)  # remove test-generated defect folders
        _, _ = Dist.write_castep_files(
            input_file=os.path.join(self.CASTEP_DATA_DIR, "castep_mod.param"),
        )
        with open(
            os.path.join(
                self.CASTEP_DATA_DIR,
                "vac_1_Cd_0/Bond_Distortion_30.0%/castep_user_parameters.param",
            )
        ) as f:
            test_input = f.readlines()[28:]  # avoid comment with file path etc
        with open("vac_1_Cd_0/Bond_Distortion_30.0%/castep.param") as f:
            generated_input = f.readlines()[28:]  # avoid comment with file path etc
        assert test_input == generated_input
        # The input_file option is tested through the test for `generate_all()`
        # (in `test_cli.py`)

    def test_write_castep_files_reused_param(self):
        """
        Test using a ``castep.param`` previously written by ``ASE``/``ShakeNBreak`` (with a stale
        ``# ASE_INTERFACE _directory`` line) as ``input_file``, with and without a byte-order mark, which
        previously redirected the generated files to the stale directory (or failed to write them), and
        in a non-UTF-8 locale encoding.
        """
        dist = input.Distortions({"vac_1_Cd": self.V_Cd_entries}, bond_distortions=[0.3], stdev=0)
        old_param = os.path.join(self.CASTEP_DATA_DIR, "vac_1_Cd_0/Bond_Distortion_30.0%/castep.param")
        with open(old_param, encoding="utf-8") as f:
            old_param_lines = f.readlines()
        assert any("_directory : /home/ireaml" in line for line in old_param_lines)
        cwd_contents = set(os.listdir())
        with tempfile.TemporaryDirectory() as tmp_dir:
            bom_param = os.path.join(tmp_dir, "bom_castep.param")
            with open(bom_param, "w", encoding="utf-8-sig") as f:
                f.writelines(old_param_lines)
            latin1_param = os.path.join(tmp_dir, "latin1_castep.param")
            with open(latin1_param, "w", encoding="latin-1") as f:  # e.g. Windows-written file
                f.writelines(["# Bond lengths in \u00c5\n", *old_param_lines])
            for i, input_file in enumerate([old_param, bom_param, latin1_param]):
                output_path = os.path.join(tmp_dir, f"run_{i}")
                with (  # locale encoding, also in UTF-8 mode (PYTHONUTF8=1; default from Python 3.15)
                    warnings.catch_warnings(record=True) as w,
                    patch("locale.getencoding", return_value="latin-1", create=True),  # Python >= 3.11
                    patch("locale.getpreferredencoding", return_value="utf-8"),  # UTF-8 mode
                ):
                    warnings.simplefilter("always")
                    dist.write_castep_files(input_file=input_file, output_path=output_path)
                assert not any("Problem setting up" in str(warning.message) for warning in w)
                folders = [root for root, _dirs, files in os.walk(output_path) if "castep.cell" in files]
                assert len(folders) > 5
                assert all(os.path.exists(f"{folder}/castep.param") for folder in folders)
                with open(f"{output_path}/vac_1_Cd_0/Bond_Distortion_30.0%/castep.param") as f:
                    generated_param_lines = f.readlines()
                assert not any("/home/ireaml" in line for line in generated_param_lines)
                generated_params, old_params = (  # parameters (incl. charge), ignoring comments/header
                    [line for line in lines if line.strip() and not line.startswith("#")]
                    for lines in [generated_param_lines, old_param_lines]
                )
                assert generated_params == old_params
            assert set(os.listdir(tmp_dir)) == {
                "bom_castep.param",
                "latin1_castep.param",
                "run_0",
                "run_1",
                "run_2",
            }
        assert set(os.listdir()) == cwd_contents

    def test_write_fhi_aims_files(self):
        """Test ``write_fhi_aims_files()`` method."""
        oxidation_states = {"Cd": +2, "Te": -2}
        bond_distortions = [0.3, 0.7]

        Dist = input.Distortions(
            {"vac_1_Cd": self.V_Cd_entries},
            oxidation_states=oxidation_states,
            bond_distortions=bond_distortions,
            local_rattle=False,
            stdev=0.25,  # old default
            seed=42,  # old default
        )

        # ASE >= 3.23 appends species defaults into control.in; stub files suffice for ``write_input``
        # without a full FHI-aims install / ``AIMS_SPECIES_DIR``:
        with tempfile.TemporaryDirectory() as species_dir:
            for Z, sym in [(48, "Cd"), (52, "Te")]:
                pathlib.Path(species_dir, f"{Z:02d}_{sym}_default").write_text(
                    f"  species        {sym}\n    nucleus      {Z}\n"
                )
            from ase.calculators.aims import Aims, AimsProfile

            profile = AimsProfile(command="fhiaims.x", default_species_directory=species_dir)

            def _control_params(path):
                """Parameter lines only (skip ASE header + appended species blocks)."""
                text = pathlib.Path(path).read_text().splitlines(keepends=True)
                seps = [i for i, line in enumerate(text) if line.startswith("#====")]
                return text[seps[1] + 1 : seps[2]]

            # Test `write_fhi_aims_files` method
            for i in self.cdte_defect_folders_old_names:
                if_present_rm(i)  # remove test-generated defect folders
            _, _ = Dist.write_fhi_aims_files(profile=profile)
            assert os.path.exists("vac_1_Cd_0/Unperturbed")

            # Test input structure file
            test_atoms = read(
                os.path.join(
                    self.FHI_AIMS_DATA_DIR,
                    "vac_1_Cd_0/Bond_Distortion_30.0%/geometry.in",
                )
            )
            generated_atoms = read("vac_1_Cd_0/Bond_Distortion_30.0%/geometry.in")
            for array_tuple in zip(
                test_atoms.get_positions(), generated_atoms.get_positions(), strict=False
            ):
                np.testing.assert_array_almost_equal(array_tuple[0], array_tuple[1], decimal=3)

            # Test input parameter file (default SnB parameters)
            assert _control_params(
                os.path.join(self.FHI_AIMS_DATA_DIR, "vac_1_Cd_0/Bond_Distortion_30.0%/control.in")
            ) == _control_params("vac_1_Cd_0/Bond_Distortion_30.0%/control.in")
            print(_control_params("vac_1_Cd_0/Bond_Distortion_30.0%/control.in"))

            # Test parameter file not written if write_structures_only = True
            for i in self.cdte_defect_folders_old_names:
                if_present_rm(i)  # remove test-generated defect folders
            _, _ = Dist.write_fhi_aims_files(write_structures_only=True)
            assert not os.path.exists("vac_1_Cd_0/Bond_Distortion_30.0%/control.in")
            assert os.path.exists("vac_1_Cd_0/Bond_Distortion_30.0%/geometry.in")

            # User defined parameters via ASE Aims calculator
            for i in self.cdte_defect_folders_old_names:
                if_present_rm(i)  # remove test-generated defect folders
            aims = Aims(
                profile=profile,
                k_grid=(1, 1, 1),
                relax_geometry=("bfgs", 5e-4),
                xc=("hse06", 0.11),
                hse_unit="A",  # Angstrom
                spin="collinear",  # Spin polarized
                default_initial_moment=0,  # Needs to be set
                hybrid_xc_coeff=0.15,
                # By default symmetry is not preserved
            )
            _, _ = Dist.write_fhi_aims_files(aims=aims, profile=profile)
            assert _control_params(
                os.path.join(
                    self.FHI_AIMS_DATA_DIR, "vac_1_Cd_0/Bond_Distortion_30.0%/control_user_parameters.in"
                )
            ) == _control_params("vac_1_Cd_0/Bond_Distortion_30.0%/control.in")

            # Deprecated ase_calculator alias still works
            for i in self.cdte_defect_folders_old_names:
                if_present_rm(i)
            with pytest.warns(DeprecationWarning, match="ase_calculator"):
                _, _ = Dist.write_fhi_aims_files(ase_calculator=aims, profile=profile)
            assert _control_params(
                os.path.join(
                    self.FHI_AIMS_DATA_DIR, "vac_1_Cd_0/Bond_Distortion_30.0%/control_user_parameters.in"
                )
            ) == _control_params("vac_1_Cd_0/Bond_Distortion_30.0%/control.in")
        # The input_file option is tested through the test for `generate_all()`
        # (in `test_cli.py`)

    def test_write_ase_files(self):
        """Test method write_ase_files."""
        oxidation_states = {"Cd": +2, "Te": -2}
        bond_distortions = [
            0.3,
        ]

        Dist = input.Distortions(
            {"vac_1_Cd": self.V_Cd_entries},
            oxidation_states=oxidation_states,
            bond_distortions=bond_distortions,
            local_rattle=False,
            stdev=0.25,  # old default
            seed=42,  # old default
        )
        # Test `write_ase_files` method
        for i in self.cdte_defect_folders_old_names:
            if_present_rm(i)  # remove test-generated defect folders
        _, _ = Dist.write_ase_files()
        assert os.path.exists("vac_1_Cd_0/Unperturbed")

        generated_input_struct = AseAtomsAdaptor.get_structure(
            read("vac_1_Cd_0/Bond_Distortion_30.0%/input_structure.xyz")
        )
        test_input_struct = AseAtomsAdaptor.get_structure(
            read(
                os.path.join(
                    self.ASE_DATA_DIR,
                    "vac_1_Cd_0/Bond_Distortion_30.0%/input_structure.xyz",
                )
            )
        )
        assert test_input_struct == generated_input_struct

        # Test PBC and charge state are kept, for every charge state of the defect
        # (``Unperturbed`` is used as it is written for all charge states, whereas bond distortion
        # folders are not when there are no neighbours to distort)
        for charge in self.V_Cd.user_charges:
            sign = "+" if charge > 0 else ""
            struct = AseAtomsAdaptor.get_structure(
                read(f"vac_1_Cd_{sign}{charge}/Unperturbed/input_structure.xyz")
            )
            assert all(struct.pbc)
            # AseAtomsAdaptor stores atoms.info["charge"] in properties; ``struct.charge`` is
            # instead computed from oxidation states
            assert struct.properties["charge"] == charge

    def test_write_ase_files_spin(self):
        """Test spin multiplicities written by write_ase_files, default and user-specified."""
        Dist = input.Distortions(
            {"vac_1_Cd": self.V_Cd_entries},
            oxidation_states={"Cd": +2, "Te": -2},
            bond_distortions=[0.3],
        )

        def read_spin(charge):
            """Read the spin multiplicity written for a given V_Cd charge state."""
            sign = "+" if charge > 0 else ""
            atoms = read(f"vac_1_Cd_{sign}{charge}/Unperturbed/input_structure.xyz")
            return atoms.info["spin"]

        # Default: lowest multiplicity for the electron count. Cd (Z=48) and Te (Z=52) are both
        # even, so neutral V_Cd has an even electron count
        with tempfile.TemporaryDirectory() as tmp_dir, contextlib.chdir(tmp_dir):
            Dist.write_ase_files()
            for charge in self.V_Cd.user_charges:
                expected_spin = 1 if charge % 2 == 0 else 2
                assert read_spin(charge) == expected_spin

        # Valid user overrides (triplet for even electron count, quartet for odd) are used, without
        # warnings; charge states not in ``spin`` keep the default
        with tempfile.TemporaryDirectory() as tmp_dir, contextlib.chdir(tmp_dir):
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always")
                Dist.write_ase_files(spin={"vac_1_Cd_0": 3, "vac_1_Cd_-1": 4})
            assert not any("Spin multiplicity" in str(w.message) for w in caught_warnings)
            assert read_spin(0) == 3
            assert read_spin(-1) == 4
            # Fallback to defaults for invalid spins
            assert read_spin(-2) == 1
            assert read_spin(1) == 2

        # Invalid user overrides warn and fall back to the default
        for invalid_spin, charge, default_spin in [
            ({"vac_1_Cd_0": 2}, 0, 1),
            ({"vac_1_Cd_-1": 0}, -1, 2),
        ]:
            with tempfile.TemporaryDirectory() as tmp_dir, contextlib.chdir(tmp_dir):
                with pytest.warns(UserWarning, match="Spin multiplicity .* is invalid"):
                    Dist.write_ase_files(spin=invalid_spin)
                assert read_spin(charge) == default_spin

    def test_apply_distortions(self):
        """Test method apply_distortions."""
        # test default `stdev` and `seed` setting in Distortions() with Int_Cd_2
        int_Cd_2 = copy.deepcopy(self.Int_Cd_2)
        int_Cd_2.user_charges = [
            0,
        ]
        int_Cd_2_entries = [
            input._get_defect_entry_from_defect(int_Cd_2, c) for c in int_Cd_2.user_charges
        ]
        dist = input.Distortions(  # don't set `stdev` or `seed`, in order to test default behaviour
            {"Int_Cd_2": int_Cd_2_entries},
            bond_distortions=[
                -0.6,
            ],
        )
        with patch("builtins.print") as mock_print:
            defects_dict, _metadata_dict = dist.apply_distortions()
        print(mock_print.call_args_list)  # for debugging

        # Check structure
        gen_struct = defects_dict["Int_Cd_2"]["charges"][0]["structures"]["distortions"][
            "Bond_Distortion_-60.0%"
        ]
        test_struct = self.Int_Cd_2_minus0pt6_struc_rattled
        for struct in [test_struct, gen_struct]:
            struct.remove_oxidation_states()
        assert test_struct == gen_struct
        mock_print.assert_any_call(
            "Applying ShakeNBreak...",
            "Will apply the following bond distortions:",
            "['-0.6'].",
            "Then, will rattle with a std dev of 0.28 Angstrom \n",
        )

        # check files are not written if `apply_distortions()` method is used
        for i in self.cdte_defect_folders_old_names:
            if_present_rm(i)  # remove test-generated defect folders
        reduced_V_Cd = copy.copy(self.V_Cd)
        reduced_V_Cd.user_charges = [0]
        reduced_V_Cd_entries = [
            input._get_defect_entry_from_defect(reduced_V_Cd, c) for c in reduced_V_Cd.user_charges
        ]
        oxidation_states = {"Cd": +2, "Te": -2}
        bond_distortions = list(np.arange(-0.6, 0.601, 0.05))
        dist = input.Distortions(
            {"vac_1_Cd": reduced_V_Cd_entries},
            oxidation_states=oxidation_states,
            bond_distortions=bond_distortions,
        )
        distortion_defect_dict, _distortion_metadata = dist.apply_distortions(
            verbose=False,
        )
        assert not os.path.exists("vac_1_Cd_0")

        # test bond distortions with interatomic distances less than 1 Angstrom are omitted,
        # unless hydrogen involved
        with warnings.catch_warnings(record=True) as w:
            bond_distortions = list(np.arange(-1.0, 0.01, 0.05))
            dist = input.Distortions(
                {"vac_1_Cd": reduced_V_Cd_entries},
                bond_distortions=bond_distortions,  # explicit distortions list without Dimer
            )
            distortion_defect_dict, _distortion_metadata = dist.apply_distortions(verbose=True)
        assert not os.path.exists("vac_1_Cd_0")

        assert len([warning for warning in w if warning.category is UserWarning]) == 5
        message_1 = (
            "Bond_Distortion_-100.0% for defect vac_1_Cd gives an interatomic "
            "distance less than 1.0 Å (0.00 Å), which is likely to give explosive "
            "forces. Omitting this distortion."
        )
        message_2 = (
            "Bond_Distortion_-95.0% for defect vac_1_Cd gives an interatomic "
            "distance less than 1.0 Å (0.23 Å), which is likely to give explosive "
            "forces. Omitting this distortion."
        )
        message_3 = (
            "Bond_Distortion_-90.0% for defect vac_1_Cd gives an interatomic "
            "distance less than 1.0 Å (0.46 Å), which is likely to give explosive "
            "forces. Omitting this distortion."
        )
        message_4 = (
            "Bond_Distortion_-85.0% for defect vac_1_Cd gives an interatomic "
            "distance less than 1.0 Å (0.69 Å), which is likely to give explosive "
            "forces. Omitting this distortion."
        )
        message_5 = (
            "Bond_Distortion_-80.0% for defect vac_1_Cd gives an interatomic "
            "distance less than 1.0 Å (0.93 Å), which is likely to give explosive "
            "forces. Omitting this distortion."
        )
        assert all(
            any(message == str(warning.message) for warning in w)
            for message in [message_1, message_2, message_3, message_4, message_5]
        )
        V_Cd_distortions_dict = distortion_defect_dict["vac_1_Cd"]["charges"][0]["structures"][
            "distortions"
        ]
        assert len(V_Cd_distortions_dict) == 16  # 16 distortions, no Dimer
        assert "Bond_Distortion_-80.0%" not in V_Cd_distortions_dict
        assert "Bond_Distortion_-75.0%" in V_Cd_distortions_dict

        # test no warning when verbose=False (default)
        with warnings.catch_warnings(record=True) as w:
            distortion_defect_dict, _distortion_metadata = dist.apply_distortions()
        assert not os.path.exists("vac_1_Cd_0")
        assert len([warning for warning in w if warning.category is UserWarning]) == 0  # no warnings
        assert not any(
            any(message == str(warning.message) for warning in w)
            for message in [message_1, message_2, message_3, message_4, message_5]
        )
        V_Cd_distortions_dict = distortion_defect_dict["vac_1_Cd"]["charges"][0]["structures"][
            "distortions"
        ]
        assert len(V_Cd_distortions_dict) == 16
        assert "Bond_Distortion_-80.0%" not in V_Cd_distortions_dict
        assert "Bond_Distortion_-75.0%" in V_Cd_distortions_dict

        # test short interatomic distance distortions not omitted when Hydrogen knocking about
        fake_hydrogen_V_Cd_dict = copy.deepcopy(self.V_Cd_dict)  # deepcopy to avoid overwriting
        fake_hydrogen_V_Cd_dict["charges"] = [0]
        fake_hydrogen_bulk = copy.deepcopy(self.cdte_doped_defect_dict["bulk"])
        fake_hydrogen_bulk["supercell"]["structure"][4].species = "H"
        fake_hydrogen_bulk["supercell"]["structure"].add_oxidation_state_by_element(
            {"Cd": +2, "Te": -2, "H": +1}
        )
        fake_hydrogen_V_Cd = input.generate_defect_object(
            fake_hydrogen_V_Cd_dict,
            fake_hydrogen_bulk,
        )
        fake_hydrogen_V_Cd_entries = [
            input._get_defect_entry_from_defect(fake_hydrogen_V_Cd, c)
            for c in fake_hydrogen_V_Cd.user_charges
        ]
        dist = input.Distortions(
            {"vac_1_Cd": fake_hydrogen_V_Cd_entries},
            bond_distortions=bond_distortions,
        )
        with warnings.catch_warnings(record=True) as w:
            distortion_defect_dict, _distortion_metadata = dist.apply_distortions(verbose=True)
        assert len([warning for warning in w if warning.category is UserWarning]) == 0  # no warnings
        assert not any(
            any(message == str(warning.message) for warning in w)
            for message in [message_1, message_2, message_3, message_4, message_5]
        )
        V_Cd_distortions_dict = distortion_defect_dict["vac_1_Cd"]["charges"][0]["structures"][
            "distortions"
        ]
        assert len(V_Cd_distortions_dict) == 21  # 21 total distortions, no Dimer
        assert "Bond_Distortion_-80.0%" in V_Cd_distortions_dict
        assert "Bond_Distortion_-75.0%" in V_Cd_distortions_dict

    def test_dict_number_electrons_user_unmatched(self):
        """Test the automatic electron count (and warning) for names not matching the input defects."""
        for name in ["v_Cd_C1_Se2.68", "typo"]:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                dist = input.Distortions(
                    [self.V_Cd_in_CdSeTe_entry],
                    dict_number_electrons_user={name: 0},
                    bond_distortions=[-0.2],
                )
            typo = name == "typo"
            assert any("do not match any of the input defects" in str(i.message) for i in w) == typo
            charges = dist.apply_distortions()[1]["defects"]["v_Cd_C1_Se2.68"]["charges"]
            assert charges[0]["num_nearest_neighbours"] == (2 if typo else 0)

    def test_apply_distortions_indices(self):
        """Test apply_distortions() method when specifying indices of atoms to distort."""
        dist = input.Distortions(
            defect_entries=[
                self.V_Cd_in_CdSeTe_entry,
            ],
            distorted_atoms=[33, 57],  # Te, Se
            bond_distortions=[
                -0.2,
            ],
        )
        output = dist.apply_distortions()
        assert output[1]["defects"]["v_Cd_C1_Se2.68"]["charges"][0]["distorted_atoms"] == [
            [57, "Se"],
            [33, "Te"],
        ]
        # dictionary form; with default (closest) neighbours, and a warning, for unmatched defect names:
        for name in ["v_Cd_C1_Se2.68", "typo"]:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                dist = input.Distortions(
                    [self.V_Cd_in_CdSeTe_entry], distorted_atoms={name: [33, 57]}, bond_distortions=[-0.2]
                )
            typo = name == "typo"
            assert any("do not match any of the input defects" in str(i.message) for i in w) == typo
            metadata = dist.apply_distortions()[1]
            assert metadata["defects"]["v_Cd_C1_Se2.68"]["charges"][0]["distorted_atoms"] == [
                [57, "Se"],
                [62, "Se"] if typo else [33, "Te"],
            ]
        # Test when user doesn't specify enough neighbours to distort
        dist = input.Distortions(
            defect_entries=[
                self.V_Cd_in_CdSeTe_entry,
            ],
            distorted_atoms=[
                33,
            ],  # Te, Se
            bond_distortions=[
                -0.2,
            ],
        )
        with warnings.catch_warnings(record=True) as w:
            output = dist.apply_distortions()
        assert (
            str(w[0].message)
            == "Only 1 atoms were specified to distort in `distorted_atoms`, but `num_nearest_neighbours`"
            " was set to 2. Will overide the indices specified in `distorted_atoms` and distort the 2"
            " closest neighbours to the defect site."
        )
        assert output[1]["defects"]["v_Cd_C1_Se2.68"]["charges"][0]["distorted_atoms"] == [
            [57, "Se"],
            [62, "Se"],
        ]

    def test_from_structures_distorted_atoms_input_indices(self):
        """
        Test that ``distorted_atoms`` for ``Distortions.from_structures()`` are indices in the input defect
        structure, which can differ from the generated defect supercell (here the interstitial is appended
        at the end of the input structure, but is at index 0 in the generated supercell), including for
        displaced (e.g. distorted or relaxed) input sites.
        """
        te_nn_indices = [53, 61]  # 2 of the 4 Te NNs (2.71 Å) of the Cd_i (index 64) in Int_Cd_2_struc
        indices = {"Cd_i_C3v_Cd2.71": te_nn_indices, "v_Cd_Td_Te2.83": [32, 41]}
        dist = input.Distortions.from_structures(
            [self.V_Cd_struc, (self.Int_Cd_2_struc, 64)],
            bulk=self.CdTe_bulk_struc,
            distorted_atoms=indices,
        )
        assert dist.distorted_atoms == {"Cd_i_C3v_Cd2.71": [54, 62], "v_Cd_Td_Te2.83": [32, 41]}
        assert indices["Cd_i_C3v_Cd2.71"] == [53, 61]

        for distorted_atoms in [te_nn_indices, {"Cd_i_C3v_Cd2.71": te_nn_indices}]:
            dist = input.Distortions.from_structures(
                [self.Int_Cd_2_struc],
                bulk=self.CdTe_bulk_struc,
                bond_distortions=[-0.3],
                stdev=0,  # no rattling, so only the distorted NNs move
                distorted_atoms=distorted_atoms,
            )
            structures = dist.apply_distortions(verbose=False)[0]["Cd_i_C3v_Cd2.71"]["charges"][0][
                "structures"
            ]  # 2 NNs distorted for Cd_i^0
            unperturbed = structures["Unperturbed"]
            distorted = structures["distortions"]["Bond_Distortion_-30.0%"]
            moved = [i for i, site in enumerate(distorted) if site.distance(unperturbed[i]) > 1e-3]
            assert len(moved) == 2
            for i in moved:
                assert any(
                    np.allclose(unperturbed[i].frac_coords, self.Int_Cd_2_struc[j].frac_coords)
                    for j in te_nn_indices
                )

        # displaced (e.g. distorted/relaxed) input sites are matched to the generated supercell sites:
        def _get_mapped_distorted_atoms(defect_struc, distorted_atoms, far_sites_warning=False):
            if isinstance(defect_struc, str):
                defect_struc = Structure.from_file(f"{self.VASP_CDTE_DATA_DIR}/{defect_struc}")
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                dist = input.Distortions.from_structures(
                    [defect_struc],
                    bulk=self.CdTe_bulk_struc,
                    bond_distortions=[-0.3],
                    stdev=0,
                    distorted_atoms=distorted_atoms,
                )
            assert any("Large site displacement" in str(warn.message) for warn in w) == far_sites_warning
            return dist, next(iter(dist.distorted_atoms.values()))

        for shift, far_sites_warning in [(0.1, False), (0.2, True)]:  # 1.3 / 2.6 Å from the bulk site
            displaced_int_cd_struc = self.Int_Cd_2_struc.copy()
            displaced_int_cd_struc.translate_sites([53], [shift, 0, 0])
            assert _get_mapped_distorted_atoms(
                displaced_int_cd_struc, te_nn_indices, far_sites_warning=far_sites_warning
            )[1] == [54, 62]
        assert _get_mapped_distorted_atoms(  # 9 & 21 are nearest to the generated interstitial site (0)
            "CdTe_Int_Cd_2_-60%_Distortion_Unrattled_POSCAR", [9, 21]
        )[1] == [10, 22]
        # relaxed Te_Cd DX: Te_Cd (63; 1.9 Å from the Cd site) is at index 0 in the generated supercell,
        # and Te 51 is displaced by 1.4 Å:
        _, dx_distorted_atoms = _get_mapped_distorted_atoms(
            "CdTe_as_1_Te_on_Cd_-2_DX_Relaxed_CONTCAR", [51, 62, 63]
        )
        assert dx_distorted_atoms == [52, 63, 0]

        for v_cd_file in [  # same site order as generated; distorted atoms as in v3.4.4
            "CdTe_V_Cd_-50%_Distortion_Unrattled_POSCAR",  # Te 32 & 41 displaced by 1.4 Å
            "vac_1_Cd_0/Bond_Distortion_-30.0%/CONTCAR",  # relaxed, Te 32 & 41 displaced by 0.9 & 1.0 Å
        ]:
            dist, mapped_distorted_atoms = _get_mapped_distorted_atoms(v_cd_file, [32, 41])
            assert mapped_distorted_atoms == [32, 41]
            structures = dist.apply_distortions(verbose=False)[0]["v_Cd_Td_Te2.83"]["charges"][0][
                "structures"
            ]
            unperturbed = structures["Unperturbed"]
            distorted = structures["distortions"]["Bond_Distortion_-30.0%"]
            moved = [i for i, site in enumerate(distorted) if site.distance(unperturbed[i]) > 1e-3]
            assert moved == [32, 41]

    def test_local_rattle(
        self,
    ):
        """Test option local_rattle of Distortions class."""
        reduced_V_Cd = copy.copy(self.V_Cd)
        reduced_V_Cd.user_charges = [0]
        reduced_V_Cd_entries = [
            input._get_defect_entry_from_defect(reduced_V_Cd, c) for c in reduced_V_Cd.user_charges
        ]
        oxidation_states = {"Cd": +2, "Te": -2}
        dist = input.Distortions(
            {"vac_1_Cd": reduced_V_Cd_entries},
            oxidation_states=oxidation_states,
            bond_distortions=[-0.3],
            local_rattle=True,  # default off
            stdev=0.28333683853583164,  # 10% of CdTe bond length, default
            seed=70,  # distortion_factor * 100, default
        )
        assert dist.local_rattle
        with patch("builtins.print") as mock_print:
            defects_dict, metadata_dict = dist.apply_distortions()
        print(mock_print.call_args_list)  # for debugging
        # test distortion info printing with auto-determined `stdev`
        mock_print.assert_any_call(
            "Applying ShakeNBreak...",
            "Will apply the following bond distortions:",
            "['-0.3'].",
            "Then, will rattle with a std dev of 0.28 Angstrom \n",
        )
        # Check structure
        defects_dict["vac_1_Cd"]["charges"][0]["structures"]["distortions"][
            "Bond_Distortion_-30.0%"
        ].remove_oxidation_states()
        assert (
            Structure.from_file(
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0_-30.0%_Distortion_tailed_off_rattle_POSCAR"
            )
            == defects_dict["vac_1_Cd"]["charges"][0]["structures"]["distortions"][
                "Bond_Distortion_-30.0%"
            ]
        )
        # Check if option written to metadata file
        assert metadata_dict["distortion_parameters"]["local_rattle"]

        # Check interstitial (internally uses defect_index rather fractional coords)
        int_Cd_2 = copy.copy(self.Int_Cd_2)
        int_Cd_2.user_charges = [
            +2,
        ]
        int_Cd_2_entries = [
            input._get_defect_entry_from_defect(int_Cd_2, c) for c in int_Cd_2.user_charges
        ]
        oxidation_states = {"Cd": +2, "Te": -2}
        dist = input.Distortions(
            {"Int_Cd_2": int_Cd_2_entries},
            oxidation_states=oxidation_states,
            bond_distortions=[
                -0.3,
            ],  # zero electron change
            local_rattle=True,  # default off
            stdev=0.28333683853583164,  # 10% of CdTe bond length, default
            seed=0,
        )
        with patch("builtins.print") as mock_print:
            defects_dict, metadata_dict = dist.apply_distortions()
        print(mock_print.call_args_list)  # for debugging

        # test distortion info printing with auto-determined `stdev`
        mock_print.assert_any_call(
            "Applying ShakeNBreak...",
            "Will apply the following bond distortions:",
            "['-0.3'].",
            "Then, will rattle with a std dev of 0.28 Angstrom \n",
        )
        gen_struct = defects_dict["Int_Cd_2"]["charges"][2]["structures"]["distortions"]["Rattled"]
        gen_struct.remove_oxidation_states()
        test_struct = Structure.from_file(
            f"{self.VASP_CDTE_DATA_DIR}/Int_Cd_2_+2_tailed_off_rattle_seed_0_stdev_0.28_POSCAR"
        )
        assert test_struct == gen_struct

    def test_default_rattle_stdev_and_seed(
        self,
    ):
        """Test default behaviour of `stdev` and `seed` in Distortions class."""
        reduced_V_Cd = copy.copy(self.V_Cd)
        reduced_V_Cd.user_charges = [0]
        reduced_V_Cd_entries = [
            input._get_defect_entry_from_defect(reduced_V_Cd, c) for c in reduced_V_Cd.user_charges
        ]
        oxidation_states = {"Cd": +2, "Te": -2}
        dist = input.Distortions(
            {"vac_1_Cd": reduced_V_Cd_entries},
            oxidation_states=oxidation_states,
            bond_distortions=[-0.3],
            local_rattle=True,  # default off
            stdev=0.28333683853583164,  # 10% of CdTe bond length, default
            seed=70,  # distortion_factor * 100, default
        )
        assert dist.local_rattle
        defects_dict, metadata_dict = dist.apply_distortions()
        # Check structure
        generated_struct = defects_dict["vac_1_Cd"]["charges"][0]["structures"]["distortions"][
            "Bond_Distortion_-30.0%"
        ]
        generated_struct.remove_oxidation_states()
        assert (
            Structure.from_file(
                f"{self.VASP_CDTE_DATA_DIR}/vac_1_Cd_0_-30.0%_Distortion_tailed_off_rattle_POSCAR"
            )
            == generated_struct
        )
        # Check if option written to metadata file
        assert metadata_dict["distortion_parameters"]["local_rattle"]

        # Check interstitial (internally uses defect_index rather fractional coords)
        int_Cd_2 = self.Int_Cd_2
        int_Cd_2.user_charges = [+2]
        int_Cd_2_entries = [
            input._get_defect_entry_from_defect(int_Cd_2, c) for c in int_Cd_2.user_charges
        ]
        oxidation_states = {"Cd": +2, "Te": -2}
        dist = input.Distortions(
            {"Int_Cd_2": int_Cd_2_entries},
            oxidation_states=oxidation_states,
            bond_distortions=[
                -0.3,
            ],  # zero electron change
            local_rattle=True,  # default off
            stdev=0.28333683853583164,  # 10% of CdTe bond length, default
            seed=0,  # distortion_factor * 100, default
        )
        defects_dict, metadata_dict = dist.apply_distortions()
        generated_struct = defects_dict["Int_Cd_2"]["charges"][2]["structures"]["distortions"]["Rattled"]
        generated_struct.remove_oxidation_states()
        test_struct = Structure.from_file(
            f"{self.VASP_CDTE_DATA_DIR}/Int_Cd_2_+2_tailed_off_rattle_seed_0_stdev_0.28_POSCAR"
        )
        assert test_struct == generated_struct

    def test_from_structures(self):
        """
        Test from_structures() method of Distortion() class.

        Implicitly, this also tests the functionality of ``input.identify_defect()``
        """
        # Test normal behaviour (no defect_index or defect_coords), with `defect_entries` as a single
        # structure
        with patch("builtins.print") as mock_print:
            dist = input.Distortions.from_structures(self.V_Cd_struc, self.CdTe_bulk_struc)
            dist.write_vasp_files()
        print(mock_print.call_args_list)  # for debugging
        for charge in [0, -1, -2]:
            assert next(
                i.defect for i in dist.defects_dict["v_Cd_Td_Te2.83"] if i.charge_state == charge
            ) == next(i.defect for i in self.cdte_defects["vac_1_Cd"] if i.charge_state == charge)

        # check expected info printing:
        mock_print.assert_any_call(
            "Applying ShakeNBreak...",
            "Will apply the following bond distortions:",
            "['-0.6', '-0.5', '-0.4', '-0.3', '-0.2', '-0.1', '0.0', '0.1', '0.2', '0.3', '0.4', "
            "'0.5', '0.6', 'Dimer (for vacancies)'].",
            "Then, will rattle with a std dev of 0.28 Angstrom \n",  # default stdev
        )
        mock_print.assert_any_call("\033[1m" + "\nDefect: v_Cd_Td_Te2.83" + "\033[0m")  # bold print
        mock_print.assert_any_call(
            "\033[1m" + "Number of missing electrons in neutral state: 2" + "\033[0m"
        )
        mock_print.assert_any_call(
            "\nDefect v_Cd_Td_Te2.83 in charge state: -2. Number of distorted neighbours: 0"
        )
        mock_print.assert_any_call(
            "\nDefect v_Cd_Td_Te2.83 in charge state: -1. Number of distorted neighbours: 1"
        )
        mock_print.assert_any_call(
            "\nDefect v_Cd_Td_Te2.83 in charge state: 0. Number of distorted neighbours: 2"
        )

        # check if correct files were created:
        V_Cd_Bond_Distortion_folder = "v_Cd_Td_Te2.83_0/Bond_Distortion_-50.0%"
        assert os.path.exists(V_Cd_Bond_Distortion_folder)
        V_Cd_POSCAR = Poscar.from_file(V_Cd_Bond_Distortion_folder + "/POSCAR")
        assert V_Cd_POSCAR.comment == "-50.0% N(Distort)=2 ~[0.0,0.0,0.0]"  # default
        assert len(V_Cd_POSCAR.site_symbols) == len(set(V_Cd_POSCAR.site_symbols))  # no duplicates
        assert V_Cd_POSCAR.structure != self.V_Cd_minus0pt5_struc_rattled
        # old default rattling

        # test interstitial generation, with defect_entries as list of structures
        # with patch("builtins.print") as mock_print:
        dist = input.Distortions.from_structures(
            [self.Int_Cd_2_struc, self.V_Cd_struc], self.CdTe_bulk_struc
        )
        dist.write_vasp_files()
        # self.assertDictEqual(
        #     dist.defects_dict,
        #     {
        #         "Cd_i_C3v": self.cdte_defects["Int_Cd_2"],
        #         "v_Cd": self.cdte_defects["vac_1_Cd"],
        #     },
        # )
        for charge in [0, -1, -2]:
            assert next(
                i.defect for i in dist.defects_dict["v_Cd_Td_Te2.83"] if i.charge_state == charge
            ) == next(i.defect for i in self.cdte_defects["vac_1_Cd"] if i.charge_state == charge)
        for charge in [0, 1, 2]:
            assert next(
                i.defect for i in dist.defects_dict["Cd_i_C3v_Cd2.71"] if i.charge_state == charge
            ) == next(i.defect for i in self.cdte_defects["Int_Cd_2"] if i.charge_state == charge)

        # check if correct files were created:
        Int_Cd_2_0_Bond_Distortion_folder = "Cd_i_C3v_Cd2.71_0/Bond_Distortion_-60.0%"
        assert os.path.exists(Int_Cd_2_0_Bond_Distortion_folder)
        Int_Cd_2_POSCAR = Poscar.from_file(Int_Cd_2_0_Bond_Distortion_folder + "/POSCAR")
        assert len(Int_Cd_2_POSCAR.site_symbols) == len(set(Int_Cd_2_POSCAR.site_symbols))  # no duplicates
        assert Int_Cd_2_POSCAR.comment == "-60.0% N(Distort)=2 ~[0.8,0.2,0.8]"
        assert (  # Int_Cd_2_minus0pt6_struc_rattled is with new default `stdev` & `seed`
            Int_Cd_2_POSCAR.structure == self.Int_Cd_2_minus0pt6_struc_rattled
        )
        self.tearDown()

        # Test defect position given with `defect_coords`
        with patch("builtins.print") as mock_print:
            dist = input.Distortions.from_structures(
                [
                    (
                        self.cdte_doped_defect_dict["vacancies"][0]["supercell"]["structure"],
                        [0, 0, 0],
                    )
                ],
                bulk=self.cdte_doped_defect_dict["bulk"]["supercell"]["structure"],
            )
        print(mock_print.call_args_list)  # for debugging
        mock_print.assert_any_call(
            "Defect charge states will be set to the range: 0 - {Defect "
            "oxidation state}, with a `padding = 1` on either side of this "
            "range."
        )
        mock_print.assert_any_call(
            "Oxidation states were not explicitly set, thus have been guessed as "
            "{'Cd': 2, 'Te': -2}. If this is unreasonable you should manually set "
            "oxidation_states"
        )
        # self.assertDictEqual(
        #     dist.defects_dict, {"v_Cd": self.cdte_defects["vac_1_Cd"]}
        # )
        for charge in [0, -1, -2]:
            assert next(
                i.defect for i in dist.defects_dict["v_Cd_Td_Te2.83"] if i.charge_state == charge
            ) == next(i.defect for i in self.cdte_defects["vac_1_Cd"] if i.charge_state == charge)

        # Test defect position given with `defect_index`
        with patch("builtins.print") as mock_print:
            dist = input.Distortions.from_structures([(self.V_Cd_struc, 0)], bulk=self.CdTe_bulk_struc)
        print(mock_print.call_args_list)  # for debugging
        # self.assertDictEqual(
        #     dist.defects_dict, {"v_Cd": self.cdte_defects["vac_1_Cd"]}
        # )
        for charge in [0, -1, -2]:
            assert next(
                i.defect for i in dist.defects_dict["v_Cd_Td_Te2.83"] if i.charge_state == charge
            ) == next(i.defect for i in self.cdte_defects["vac_1_Cd"] if i.charge_state == charge)

        # Most cases already tested in test_cli.py for `snb-generate`` (which uses
        # the same function under the hood). Here we sanity check 2 more cases

        # Test defect_coords working even when slightly off correct site
        with patch("builtins.print") as mock_print:
            dist = input.Distortions.from_structures(
                [
                    (
                        self.Int_Cd_2_struc,
                        [
                            0.8,  # 0.8125,  # actual Int_Cd_2 site
                            0.15,  # 0.1875,
                            0.85,  # 0.8125,
                        ],
                    )
                ],
                bulk=self.CdTe_bulk_struc,
            )
        print(mock_print.call_args_list)  # for debugging
        assert dist.defects_dict["Cd_i_C3v_Cd2.71"][0].defect.defect_site_index == 0
        assert list(dist.defects_dict["Cd_i_C3v_Cd2.71"][0].defect.defect_structure[0].frac_coords) == [
            0.8125,
            0.1875,
            0.8125,
        ]

        # Test wrong type for defect index/coords
        with warnings.catch_warnings(record=True) as w:
            dist = input.Distortions.from_structures(
                [(self.V_Cd_struc, "wrong type!")], bulk=self.CdTe_bulk_struc
            )  # defect index as
            # string
        assert (
            str(w[0].message)
            == "Unrecognised format for defect frac_coords/index: wrong type! in `defect_entries`. If"
            " specifying frac_coords, it should be a list or numpy array, or if specifying defect"
            " index, should be an integer. Got type <class 'str'> instead. Will proceed with auto-site"
            " matching."
        )
        for charge in [0, -1, -2]:
            assert next(
                i.defect for i in dist.defects_dict["v_Cd_Td_Te2.83"] if i.charge_state == charge
            ) == next(i.defect for i in self.cdte_defects["vac_1_Cd"] if i.charge_state == charge)

        # Test wrong type for `defect_entries`
        with pytest.raises(TypeError) as e:
            dist = input.Distortions.from_structures(
                "wrong type!", bulk=self.CdTe_bulk_struc
            )  # `defect_entries` as string
        assert "Wrong format for `defect_entries`. Should be a list of pymatgen Structure objects" in str(
            e.value
        )

        if_present_rm(os.path.join("Cd_i_C3v_Cd2.71_+3"))
        if_present_rm(os.path.join("v_Cd_Td_Te2.83_-3"))  # default padding

        # Test padding usage
        # test default
        dist = input.Distortions.from_structures(self.V_Cd_struc, self.CdTe_bulk_struc)
        dist.write_vasp_files()
        defect_name = "v_Cd_Td_Te2.83"
        assert os.path.exists(f"{defect_name}_+1/Bond_Distortion_-30.0%/POSCAR")
        assert not os.path.exists(f"{defect_name}_+2")
        assert os.path.exists(f"{defect_name}_-3")
        self.tearDown()

        # test explicitly set
        dist = input.Distortions.from_structures(self.V_Cd_struc, self.CdTe_bulk_struc, padding=4)
        dist.write_vasp_files()
        assert os.path.exists(f"{defect_name}_+4/Bond_Distortion_-30.0%/POSCAR")
        assert not os.path.exists(f"{defect_name}_+5")
        assert os.path.exists(f"{defect_name}_-6")
        assert not os.path.exists(f"{defect_name}_-7")
