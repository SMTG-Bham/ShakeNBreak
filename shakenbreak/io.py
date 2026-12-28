"""
Module to parse input and output files for VASP, Quantum Espresso,
FHI-aims, CASTEP and CP2K.
"""

import contextlib
import datetime as dt
import locale
import os
import re
import warnings

from ase.io import read
from ase.io.espresso import read_fortran_namelist
from monty.io import reverse_readfile
from monty.re import regrep
from monty.serialization import dumpfn, loadfn
from pymatgen.core.structure import Structure
from pymatgen.core.units import Energy
from pymatgen.io.ase import AseAtomsAdaptor

aaa = AseAtomsAdaptor()

# A YAML comment keeps the energy dictionary compatible with existing readers.
_CASTEP_CACHE_MARKER = "# ShakeNBreak CASTEP: last SCF energy (eV)"

DEFAULT_STRUCTURE_FILENAMES = {
    "vasp": "CONTCAR",
    "espresso": "espresso.out",
    "cp2k": "cp2k.restart",
    "fhi-aims": "geometry.in.next_step",
    "castep": "castep.castep",
    "ase": "ase_relaxed.xyz",
}


def parse_energies(
    defect: str,
    path: str | None = ".",
    code: str | None = "vasp",
    filename: str | None = "OUTCAR",
    verbose: bool = False,
) -> str:
    r"""
    Parse final energy for all distortions present in the given defect
    directory and write them to a ``yaml`` file in the defect directory.
    Returns the ``energies_file`` path.

    Args:
        defect (:obj:`str`):
            Name of defect to parse, including charge state. Should match the
            name of the defect folder.
        path (:obj:`str`):
            Path to the top-level directory containing the defect folder.
            Defaults to current directory (".").
        code (:obj:`str`):
            Name of ab-initio code used to run the geometry optimisations, case
            insensitive. Options include: "vasp", "cp2k", "espresso", "castep",
            "fhi-aims" and "ase". Defaults to "vasp".
        filename (:obj:`str`):
            Filename of the output file, if different from the ShakeNBreak defaults
            that are defined in the default input files:
            (i.e. vasp: "OUTCAR", cp2k: "relax.out", espresso: "espresso.out",
            castep: "\*.castep" (or "\*.castep.gz"), fhi-aims: "aims.out", ase: "ase_relaxed.xyz")
            Defaults to the ``ShakeNBreak`` default filenames.
        verbose (:obj:`bool`):
            If True, print information about renamed/saved-over files.
            Defaults to False.

    Returns:
        :obj:`str`:
            Path to the ``energies_file``.
    """
    from shakenbreak.analysis import _format_distortion_names, _sort_data

    defect = os.path.normpath(defect)  # remove trailing slash if present

    def _match(filename, grep_string):
        """Helper function to grep for a string in a file."""
        try:
            return regrep(
                filename=filename,
                patterns={"match": grep_string},
                reverse=True,
                terminate_on_match=True,
            )["match"]
        except Exception:
            return None

    def sort_energies(defect_energies_dict):
        """Order dict items by key (e.g. from -0.6 to 0 to +0.6)."""
        # sort distortions
        sorted_energies_dict = {
            "distortions": dict(
                sorted(
                    defect_energies_dict["distortions"].items(),
                    key=lambda k: (0, k[0]) if isinstance(k[0], float) else (1, k[0]),
                    # to deal with list of both floats and strings
                    # (https://www.geeksforgeeks.org/sort-mixed-list-in-python/)
                )
            )
        }
        if "Unperturbed" in defect_energies_dict:
            sorted_energies_dict["Unperturbed"] = defect_energies_dict["Unperturbed"]
        if "Dimer" in defect_energies_dict:
            sorted_energies_dict["Dimer"] = defect_energies_dict["Dimer"]
        return sorted_energies_dict

    def save_file(energies):
        """Save yaml file with final energies for each distortion."""
        if os.path.exists(energies_file):
            if not legacy_castep and loadfn(energies_file) == energies:
                return
            # Preserve the original CASTEP backup even if another run finishes in the same minute.
            time_format = "%Y-%m-%d-%H-%M-%S-%f" if is_castep else "%Y-%m-%d-%H-%M"
            timestamp = dt.datetime.now().strftime(time_format)
            backup = f"{defect_dir}/{defect}_{timestamp}.yaml"
            if verbose:
                print(f"Moving old {energies_file} to {backup} to avoid overwriting")
            os.replace(energies_file, backup)

        dumpfn(energies, energies_file)
        if is_castep:
            with open(energies_file, "a", encoding="utf-8") as f:
                f.write(f"{_CASTEP_CACHE_MARKER}\n")

    def parse_vasp_energy(defect_dir, dist, energy, outcar):
        """Parse VASP energy from ``OUTCAR`` file."""
        converged = False
        if os.path.exists(os.path.join(defect_dir, dist, "OUTCAR")):
            outcar = os.path.join(defect_dir, dist, "OUTCAR")
        elif filename and os.path.exists(os.path.join(defect_dir, dist, filename)):
            outcar = os.path.join(defect_dir, dist, filename)
        if outcar:  # regrep faster than using Outcar/vasprun class
            with contextlib.suppress(IndexError):
                energy = _match(outcar, r"entropy=.*energy\(sigma->0\)\s+=\s+([\d\-\.]+)")[0][0][
                    0
                ]  # Energy of first match
                converged = _match(outcar, "required accuracy")  # check if ionic relaxation converged
            if not converged:
                converged = _match(outcar, "considering this converged")
        return converged, energy, outcar

    def parse_espresso_energy(defect_dir, dist, energy, espresso_out):
        """Parse Quantum Espresso energy from ``espresso.out`` file."""
        if os.path.exists(os.path.join(defect_dir, dist, "espresso.out")):  # default SnB output filename
            espresso_out = os.path.join(defect_dir, dist, "espresso.out")
        elif filename and os.path.exists(os.path.join(defect_dir, dist, filename)):
            espresso_out = os.path.join(defect_dir, dist, filename)
        if espresso_out:
            energy_in_Ry = _match(espresso_out, r"!    total energy\s+=\s+([\d\-\.]+)")
            if energy_in_Ry:
                # Energy of first match, in Rydberg
                energy = float(Energy(float(energy_in_Ry[0][0][0]), "Ry").to("eV"))
        return True, energy, espresso_out  # no check for ionic convergence in QE

    def parse_cp2k_energy(defect_dir, dist, energy, cp2k_out):
        """Parse CP2K energy from relax.out file."""
        converged = False
        if os.path.exists(os.path.join(defect_dir, dist, "relax.out")):
            cp2k_out = os.path.join(defect_dir, dist, "relax.out")
        elif filename and os.path.exists(os.path.join(defect_dir, dist, filename)):
            cp2k_out = os.path.join(defect_dir, dist, filename)
        if cp2k_out:
            converged = _match(cp2k_out, "GEOMETRY OPTIMIZATION COMPLETED")  # check if ionic
            # relaxation is converged
            energy_in_Ha = _match(cp2k_out, r"Total energy:\s+([\d\-\.]+)")  # Energy of first
            # match in Hartree
            if energy_in_Ha:
                energy = float(Energy(energy_in_Ha[0][0][0], "Ha").to("eV"))
            else:
                warnings.warn(
                    f"No energy found in {cp2k_out} (e.g. calculation only just started), skipping"
                )
        return converged, energy, cp2k_out

    def parse_castep_energy(defect_dir, dist, energy, castep_out):
        """Parse CASTEP energy from .castep file."""
        converged = False
        output_files = sorted(  # prefer uncompressed output, if both present
            (
                file
                for file in os.listdir(f"{defect_dir}/{dist}")
                if file.endswith((".castep", ".castep.gz"))
            ),
            key=lambda file: file.endswith(".gz"),
        )
        if output_files and os.path.exists(f"{defect_dir}/{dist}/{output_files[0]}"):
            castep_out = f"{defect_dir}/{dist}/{output_files[0]}"
        elif filename and os.path.exists(os.path.join(defect_dir, dist, filename)):
            castep_out = os.path.join(defect_dir, dist, filename)
        if castep_out:
            # Read backwards through the latest run (outputs are appended to on restart), taking the
            # last SCF energy (E-0.5TS with smearing, dispersion-corrected with SEDC).
            energy_pattern = re.compile(
                r"(?:Final energy(?:, E)?|NB est\. 0K energy \(E-0\.5TS\)|Dispersion corrected final "
                r"energy\*(?:, Ecor)?|NB dispersion corrected est\. 0K energy\* \(Ecor-0\.5TS\))"
                r"\s+=\s+([\d\-\.Ee+]+)",
            )
            with contextlib.suppress(OSError, EOFError, UnicodeDecodeError):
                for line in reverse_readfile(castep_out):
                    if "Welcome to" in line and "CASTEP" in line:
                        break  # start of the latest run
                    if "Geometry optimization completed successfully" in line:
                        converged = True
                    if energy is None and (match := energy_pattern.search(line)):
                        energy = match.group(1)
            if energy is None:
                warnings.warn(
                    f"No energy found in {castep_out} (e.g. calculation only just started), skipping"
                )
        return converged, energy, castep_out

    def parse_fhi_aims_energy(defect_dir, dist, energy, aims_out):
        """Parse FHI-aims energy from .out file."""
        converged = False
        if os.path.exists(os.path.join(defect_dir, dist, "aims.out")):
            aims_out = os.path.join(defect_dir, dist, "aims.out")
        elif filename and os.path.exists(os.path.join(defect_dir, dist, filename)):
            aims_out = os.path.join(defect_dir, dist, filename)
        if aims_out:
            converged = _match(aims_out, "converged.")  # check if ionic relaxation is converged
            # Convergence string deduced from:
            # https://fhi-aims-club.gitlab.io/tutorials/basics-of-running-fhi-aims/3-Periodic-Systems/
            # and https://gitlab.com/fhi-aims-club/tutorials/basics-of-running-fhi-aims/-/
            # blob/master/Tutorial/3-Periodic-Systems/solutions/Si/PBE_relaxation/aims.out
            energy = _match(
                aims_out,
                r"\| Total energy of the DFT / Hartree-Fock s.c.f. calculation\s+:\s+([\d\-\.]+)",
            )
            if energy:
                energy = energy[0][0][0]  # Energy of first match in eV
        return converged, energy, aims_out

    def parse_ase_energy(defect_dir, dist, energy, ase_out):
        """Parse ASE calculator energies from .xyz files."""
        converged = False
        if os.path.exists(
            os.path.join(defect_dir, dist, "ase_relaxed.xyz")
        ):  # Default SnB output filename
            ase_out = os.path.join(defect_dir, dist, "ase_relaxed.xyz")
        elif filename and os.path.exists(os.path.join(defect_dir, dist, filename)):
            ase_out = os.path.join(defect_dir, dist, filename)
        if ase_out:
            with contextlib.suppress(Exception):  # e.g. empty or truncated file
                atoms = read(ase_out)
                converged = atoms.info.get("converged", True)  # assume converged if flag not present
                if atoms.calc is not None:  # no calculator: no energy in the file
                    # None if the file has no energy
                    energy = atoms.calc.get_property("energy", atoms, allow_calculation=False)
            if energy is None:
                warnings.warn(f"No energy found in {ase_out} (e.g. empty or incomplete file), skipping")
        return converged, energy, ase_out

    energies = {"distortions": {}}  # maps each distortion to the energy of the optimised structure

    if defect == os.path.basename(os.path.normpath(path)) and not os.path.isdir(f"{path}/{defect}"):
        # if ``defect`` is in end of ``path`` and ``path`` doesn't have a subdirectory called ``defect``
        # then remove defect from end of path
        path = os.path.dirname(path)

    defect_dir = f"{path}/{defect}"
    if not os.path.isdir(defect_dir):
        orig_defect_name = defect
        defect = defect.replace("+", "")  # try removing '+' from defect name, old format
        defect_dir = f"{path}/{defect}"  # try removing '+' from defect name, old format

        if not os.path.isdir(defect_dir):
            warnings.warn(
                f"Defect folder '{orig_defect_name}' not found in '{path}'. Please check these folders "
                f"and paths."
            )
            return None

    dist_dirs = [
        dir
        for dir in os.listdir(defect_dir)
        if os.path.isdir(os.path.join(defect_dir, dir))
        and any(
            substring in dir
            for substring in [
                "Bond_Distortion",
                "Rattled",
                "Unperturbed",
                "Dimer",
            ]  # distortion directories
        )
        and "High_Energy" not in dir
    ]

    # load previously-parsed energies file if present
    energies_file = f"{defect_dir}/{defect}.yaml"
    is_castep = code.lower() == "castep"
    legacy_castep = False
    prev_energies_dict = {}
    if os.path.exists(energies_file):
        if is_castep:
            with open(energies_file, encoding="utf-8") as f:
                legacy_castep = _CASTEP_CACHE_MARKER not in f.read().splitlines()
        if legacy_castep:
            warnings.warn(
                f"Ignoring {energies_file}: CASTEP energies parsed before v3.4.5 may be missing "
                "exponents. Restore all CASTEP outputs and re-parse to include missing distortions."
            )
        else:
            with contextlib.suppress(Exception):
                prev_energies_dict = _sort_data(energies_file, verbose=False)[0] or {}

    # Parse energies and write them to file
    for dist in dist_dirs:
        outcar = None
        energy = None
        converged = False
        if code.lower() == "vasp":
            converged, energy, outcar = parse_vasp_energy(defect_dir, dist, energy, outcar)
        elif code.lower() in [
            "espresso",
            "quantum_espresso",
            "quantum-espresso",
            "quantumespresso",
        ]:
            converged, energy, outcar = parse_espresso_energy(defect_dir, dist, energy, outcar)
        elif code.lower() == "cp2k":
            converged, energy, outcar = parse_cp2k_energy(defect_dir, dist, energy, outcar)
        elif is_castep:
            converged, energy, outcar = parse_castep_energy(defect_dir, dist, energy, outcar)
        elif code.lower() in ["fhi-aims", "fhi_aims", "fhiaims"]:
            converged, energy, outcar = parse_fhi_aims_energy(defect_dir, dist, energy, outcar)
        elif code.lower() == "ase":
            converged, energy, outcar = parse_ase_energy(defect_dir, dist, energy, outcar)

        if _format_distortion_names(dist) != "Label_not_recognized":
            dist_name = _format_distortion_names(dist)
        else:
            dist_name = dist

        if energy:
            if "Unperturbed" in dist:
                energies[dist_name] = float(energy)
            else:
                energies["distortions"][dist_name] = float(energy)

            if not converged:
                print(f"{dist} for {defect} is not fully relaxed")

        elif is_castep and outcar:
            # The current run has no energy yet. Don't restore a previous run's value below.
            prev_energies_dict.get("distortions", {}).pop(dist_name, None)
            prev_energies_dict.pop(dist_name, None)
        elif not outcar:
            # check if energy not found, but was previously parsed, then add to dict
            if dist_name in prev_energies_dict:
                energies[dist_name] = prev_energies_dict[dist_name]
            elif "distortions" in prev_energies_dict and dist_name in prev_energies_dict["distortions"]:
                energies["distortions"][dist_name] = prev_energies_dict["distortions"][dist_name]
            elif f"{dist}_High_Energy" not in dist_dirs:  # don't warn if was renamed to High_Energy
                warnings.warn(f"No output file in {dist} directory")

    if energies["distortions"]:
        if "Unperturbed" in energies and all(
            value - energies["Unperturbed"] > 0.1 for value in energies["distortions"].values()
        ):
            warnings.warn(
                f"All distortions parsed for {defect} are >0.1 eV higher energy than unperturbed, "
                f"indicating problems with the relaxations. You should first check if the calculations "
                f"finished ok for this defect species and if this defect charge state is reasonable ("
                f"often this is the result of an unreasonable charge state). If both checks pass, "
                f"you likely need to adjust the `stdev` rattling parameter (can occur for "
                f"hard/ionic/magnetic materials); see "
                f"https://shakenbreak.readthedocs.io/en/latest/Tips.html#hard-ionic-magnetic-materials\n"
                f"This often indicates a complex PES with multiple minima, thus energy-lowering "
                f"distortions particularly likely, so important to test with reduced `stdev`!"
            )

        elif (
            "Unperturbed" in energies
            and all(value - energies["Unperturbed"] < -0.1 for value in energies["distortions"].values())
            and len(energies["distortions"]) > 2
        ):
            warnings.warn(
                f"All distortions parsed for {defect} are <-0.1 eV lower energy than unperturbed. If "
                f"this happens for multiple defects/charge states, it can indicate that a bulk phase "
                f"transformation is occurring within your defect supercell. If so, see "
                f"https://shakenbreak.readthedocs.io/en/latest/Tips.html#bulk-phase-transformations for "
                f"advice on dealing with this phenomenon."
            )

    else:
        # check if distortion directories were present but were all "*High_Energy*"
        try:
            high_energy_dist_dirs = [
                dir
                for dir in os.listdir(defect_dir)
                if os.path.isdir(os.path.join(defect_dir, dir))
                and any(
                    substring in dir
                    for substring in [
                        "Bond_Distortion",
                        "Rattled",
                        "Unperturbed",
                        "Dimer",
                    ]
                )
                and "High_Energy" in dir
            ]
        except FileNotFoundError:  # no "*High_Energy*" distortion folders
            high_energy_dist_dirs = []
        if (
            high_energy_dist_dirs
        ):  # "*High_Energy*" distortion directories present and no distortion energies parsed
            warnings.warn(
                f"All distortions for {defect} gave positive energies or forces errors, indicating "
                f"problems with these relaxations. You should first check that no user INCAR setting is "
                f"causing this issue. If not, you likely need to adjust the `stdev` rattling parameter ("
                f"can occur for hard/ionic/magnetic materials); see "
                f"https://shakenbreak.readthedocs.io/en/latest/Tips.html#hard-ionic-magnetic-materials."
            )
        else:
            warnings.warn(
                f"Energies could not be parsed for defect '{defect}' in '{path}'. If these directories "
                f"are correct, check calculations have converged, and that distortion subfolders match "
                f"ShakeNBreak naming (e.g. Bond_Distortion_xxx, Rattled, Unperturbed)"
            )

    # if any entries in prev_energies_dict not in energies_dict, add to energies_dict and
    # warn user about output files not being parsed for this entry
    if prev_energies_dict:
        for key, value in prev_energies_dict.items():
            if key not in energies:
                energies[key] = value
                warnings.warn(
                    f"No output file in {key} directory, but previous parsed result found in "
                    f"{energies_file}, using this."
                )
            elif key == "distortions":
                for key2, value2 in prev_energies_dict["distortions"].items():
                    if key2 not in energies["distortions"]:
                        energies["distortions"][key2] = value2
                        warnings.warn(
                            f"No output file in {key2} directory, but previous parsed result found in "
                            f"{energies_file}, using this."
                        )

    energies = sort_energies(energies)
    if energies != {"distortions": {}} or (is_castep and os.path.exists(energies_file)):
        save_file(energies)

    return energies_file


# Parsing output structures of different codes
def read_vasp_structure(
    file_path: str,
) -> Structure | str:
    """
    Read VASP structure from ``file_path`` and convert to ``pymatgen`` Structure
    object.

    Args:
        file_path (:obj:`str`):
            Path to VASP ``CONTCAR`` file

    Returns:
        :obj:`Structure`:
            ``pymatgen`` ``Structure`` object
    """
    filename = file_path.replace("\\", "/")  # for Windows compatibility
    if not os.path.isfile(filename):
        # check if there's an equivalent high-energy folder, and if so don't warn
        if not os.path.exists(filename.rsplit("/", 1)[0] + "_High_Energy"):
            warnings.warn(
                f"{filename} file doesn't exist, storing as 'Not converged'. Check path & relaxation."
            )
        return "Not converged"

    try:
        return Structure.from_file(filename)
    except Exception as exc:
        warnings.warn(
            f"Problem parsing structure from {filename}; {exc!r}. Storing as "
            f"'Not converged'. Check file & relaxation."
        )
        return "Not converged"


def read_structure_w_ase(
    filename: str,
) -> Structure | str:
    """
    Reads a structure from ``QE``/``FHI-aims``/``CP2K``/``CASTEP`` output file,
    or an ASE extended XYZ file, using ``ASE``, and
    return it as a ``pymatgen`` ``Structure``. Any ``atoms.info`` entries (e.g.
    ``charge``, ``spin``) are kept in ``Structure.properties``.

    Args:
        filename (:obj:`str`):
            Path to the output file.

    Returns:
        :obj:`Structure`:
            ``pymatgen`` ``Structure`` object
    """
    if not os.path.exists(filename):
        raise FileNotFoundError(f"File {filename} does not exist!")
    try:
        # ``ASE`` doesn't recognise the ``.next_step`` extension (``FHI-aims``):
        file_format = "aims" if str(filename).endswith(".next_step") else None
        with warnings.catch_warnings():  # ignore ``CASTEP`` warnings listed in the output file
            warnings.filterwarnings("ignore", module="ase.io.castep")
            atoms = read(filename=filename, format=file_format)
        structure = Structure.from_ase_atoms(atoms)
        structure = structure.get_sorted_structure()  # sort sites by EN
    except Exception as exc:
        warnings.warn(
            f"Problem parsing structure from {filename}; {exc!r}. Storing as "
            f"'Not converged'. Check file & relaxation."
        )
        structure = "Not converged"
    return structure


def parse_structure(
    code: str,
    structure_path: str,
    structure_filename: str | None = None,
) -> Structure | str:
    """
    Parses the output structure from different codes (VASP, CP2K, Quantum Espresso,
    CASTEP, FHI-aims, ase) and converts it to a ``pymatgen`` ``Structure`` object.

    Args:
        code (:obj:`str`):
            Code used for geometry optimizations. Valid code names are:
            "vasp", "espresso", "cp2k", "castep" and "fhi-aims", "ase" (case insensitive).
        structure_path (:obj:`str`):
            Path to directory containing the structure file.
        structure_filename (:obj:`str`):
            Name of the structure file or the output file containing the
            optimized structure. If not set, the following values will be used
            for each code:

            - ``VASP``: "CONTCAR",
            - ``cp2k``: "cp2k.restart" (The restart file is used),
            - ``Quantum Espresso``: "espresso.out",
            - ``CASTEP``: "castep.castep" (castep output file is used)
            - ``Fhi-AIMS``: "geometry.in.next_step"
            - ``ase``: "ase_relaxed.xyz"

    Returns:
        :obj:`Structure`:
            ``pymatgen`` ``Structure`` object
    """
    if not structure_filename:
        structure_filename = DEFAULT_STRUCTURE_FILENAMES.get(code.lower())

    filepath = f"{structure_path}/{structure_filename}"
    if code.lower() == "vasp":
        return read_vasp_structure(filepath)
    return read_structure_w_ase(filepath)


# Parse code input files
def _read_input_file_lines(path: str) -> list:
    """
    Read the lines of a user input file, skipping any byte-order mark (BOM,
    e.g. from Windows editors) and falling back to the locale encoding if
    not UTF-8 (e.g. files written by ASE on Windows).
    """
    try:
        with open(path, encoding="utf-8-sig") as f:
            return f.readlines()
    except UnicodeDecodeError:  # getencoding (Python >= 3.11) also gives the locale encoding in UTF-8 mode
        encoding = (
            locale.getencoding() if hasattr(locale, "getencoding") else locale.getpreferredencoding(False)
        )
        with open(path, encoding=encoding) as f:
            return f.readlines()


def parse_qe_input(path: str) -> dict:
    """
    Parse the input file of Quantum Espresso and return it as a dictionary
    of the parameters. Cards (e.g. ``HUBBARD``) are returned as lists of
    their lines, excluding those with structure / pseudopotential / k-point
    info (which are re-written for the distorted structures).

    Args:
        path (:obj:`str`):
            Path to the Quantum Espresso input file.

    Returns: :obj:`dict`
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File {path} does not exist!")
    cards = (
        "ATOMIC_SPECIES",
        "ATOMIC_POSITIONS",
        "K_POINTS",
        "ADDITIONAL_K_POINTS",
        "CELL_PARAMETERS",
        "CONSTRAINTS",
        "OCCUPATIONS",
        "ATOMIC_VELOCITIES",
        "HUBBARD",
        "ATOMIC_FORCES",
        "SOLVENTS",
    )
    # ``ASE`` only recognises single quotes as string delimiters, and doesn't skip "#" comments
    lines = [line.partition("#")[0].replace('"', "'") for line in _read_input_file_lines(path)]
    namelists, card_lines = read_fortran_namelist(lines)
    params = {section.upper(): dict(values) for section, values in namelists.items()}
    card = None
    for line in card_lines:
        if line.upper().startswith(cards):
            card = line.split()[0].upper()
            params[card] = [line]
        elif card is None:  # namelist ended early, by a "/" in an unquoted string
            raise ValueError(
                f"Could not parse line '{line}' in {path}. Note that string values (e.g. paths) in "
                "Quantum Espresso input files must be enclosed in quotes."
            )
        else:  # keep card lines as is (keys can be repeated)
            params[card].append(line)
    # Remove structure info (if present), as will be re-written with distorted structures
    for section in [
        "ATOMIC_SPECIES",
        "ATOMIC_POSITIONS",
        "K_POINTS",
        "ADDITIONAL_K_POINTS",
        "CELL_PARAMETERS",
    ]:
        params.pop(section, None)
    if "SYSTEM" in params:
        for key in ["celldm(1)", "nat", "ntyp", "ibrav"]:
            params["SYSTEM"].pop(key, None)
    return params


def parse_fhi_aims_input(path: str) -> dict:
    """
    Parse the input file of FHI-aims and return it as a dictionary
    of the parameters.

    Args:
        path (:obj:`str`):
            Path to the Quantum Espresso input file.

    Returns: :obj:`dict`
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File {path} does not exist!")
    lines = _read_input_file_lines(path)
    params = {}
    for raw_line in lines:
        line = raw_line.strip().partition("#")[0]  # ignore in-line comments
        if line.startswith(("#", "!", "/")):
            continue
        if len(line.split()) > 1:
            if len(line.split()) > 2:
                key, values = line.split()[0], line.split()[1:]
                # Convent numeric values to float
                # (necessary when feeding into the ASE calculator)
                for i in range(len(values)):
                    with contextlib.suppress(Exception):  # Convent numeric values to float
                        values[i] = float(values[i])
            else:
                key, values = line.split()[0], line.split()[1]
                with contextlib.suppress(Exception):
                    values = float(values)
            params[key.strip()] = values
    return params
