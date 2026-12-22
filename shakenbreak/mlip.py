"""Relax ShakeNBreak distortion folders with ASE calculators (e.g. MLIPs)."""

import contextlib
import os
import warnings
from pathlib import Path

import ase.optimize
import numpy as np
from ase.io import read, write

# Per-atom columns written to the output xyz files. Leaves out per-atom energies (and per-atom
# stresses) from the calculator; the total energy and stress are still written in the header.
XYZ_COLUMNS = ["symbols", "positions", "forces"]


def _load_mlip_calculator(mlip: str, model: str, device: str = "cpu", head: str | None = None):
    """Build an ASE calculator for the chosen MLIP."""
    mlip = mlip.lower()

    if mlip == "mace":
        # torch emits FutureWarnings ("torch.jit.script/load is not supported...")
        # when MACE is imported and its model is loaded.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=".*torch.jit.* is not supported in Python 3.14", category=FutureWarning
            )
            try:
                from mace.calculators import MACECalculator, mace_mp
            except ImportError as err:
                raise ImportError(
                    "MACE is not installed in this environment. Please install with "
                    "`pip install mace-torch`"
                ) from err

            # head=None is fine for single-head models; MACE raises for multihead models without a head.
            if os.path.isfile(model):
                calc = MACECalculator(model_paths=model, device=device, default_dtype="float64", head=head)
            else:
                calc = mace_mp(model=model, device=device, default_dtype="float64", head=head)

        if head and head not in calc.available_heads:
            raise ValueError(f"Head '{head}' not in model heads: {calc.available_heads}")
        return calc

    if mlip == "nequip":
        try:
            from nequip.integrations.ase import NequIPCalculator
        except ImportError as err:
            raise ImportError(
                "NequIP is not installed in this environment. Please install with " "`pip install nequip`"
            ) from err

        return NequIPCalculator.from_compiled_model(model, device=device)

    raise ValueError(f"Unsupported MLIP '{mlip}'. Options: 'mace', 'nequip'.")


def _check_calc_label(atoms, calc_label: str | None, filename: str):
    """
    Raise an error if ``atoms`` (read from ``filename``) was relaxed with a different model
    than ``calc_label``, as energies from different models aren't comparable. Structures
    without a label are not checked.
    """
    previous_label = atoms.info.get("calc_label")
    if calc_label and previous_label and previous_label != calc_label:
        raise ValueError(
            f"{filename} was relaxed with '{previous_label}', not '{calc_label}'. Move or delete "
            f"ase_relaxed.xyz and ase_relax_trj.xyz to rerun with the new model, or relax a copy "
            f"of the folders."
        )


def _ase_distortion_dirs(path, input_file: str = "input_structure.xyz") -> list:
    """
    Parse distortion directories in the specified path that contain an ASE input
    structure ``input_file`` (by default ``input_structure.xyz``).
    """
    distortion_prefixes = ("Rattled", "Unperturbed", "Bond_Distortion", "Dimer")
    dist_dirs = []

    for dist_path in sorted(Path(path).iterdir()):
        if dist_path.name.startswith(distortion_prefixes) and (dist_path / input_file).is_file():
            dist_dirs.append(str(dist_path))
    return dist_dirs


def _find_ase_distortion_dirs(input_file: str = "input_structure.xyz") -> list:
    """
    Find the distortion folders (containing ``input_file``, by default
    ``input_structure.xyz``) to relax, relative to the current directory: just ``"."`` if run
    within a distortion folder, the distortion folders of the current directory if run within
    a defect folder, otherwise the distortion folders of every defect folder in the current
    directory.
    """
    # Imported here so that importing mlip.py doesn't import the CLI (click etc.)
    from shakenbreak.cli import _parse_defect_dirs, _running_in_defect_dir

    # Within a distortion folder
    if os.path.isfile(input_file):
        return ["."]

    # Within a defect folder
    if _running_in_defect_dir(
        path=".",
        warning_substring="calculations will only be run for the distortion folders in this directory.",
    ):
        return _ase_distortion_dirs(".", input_file=input_file)

    # Within the directory containing the defect folders
    dist_dirs = []
    for defect_dir in sorted(_parse_defect_dirs(".")):
        dist_dirs += _ase_distortion_dirs(defect_dir, input_file=input_file)
    return dist_dirs


def relax_distortion_folder(
    path: str,
    calc,
    input_file: str = "input_structure.xyz",
    optimiser: str = "BFGS",
    fmax: float = 0.05,
    steps: int = 100,
    calc_label: str | None = None,
) -> tuple[float, bool]:
    """
    Relax the structure in a single distortion folder with an ASE calculator.

    Relaxes the atomic positions with a fixed cell (as for VASP ``ISIF = 2``), writing a frame
    to ``ase_relax_trj.xyz`` at every step, and the final structure, with energy, forces and
    ``atoms.info["converged"]``, to ``ase_relaxed.xyz`` at the end.

    Folders whose ``ase_relaxed.xyz`` is converged are skipped. Otherwise, if
    ``ase_relax_trj.xyz`` exists (from an unconverged run, or one killed partway through,
    the relaxation restarts from its last frame, else from ``input_file``.
    Warning: reruns do not start from `ase_relaxed.xyz`, and the trajectory file is required.
    If `input_structure.xyz` has been regenerated, existing trajectory/relaxation files need to be
    deleted before re-running.

    Args:
        path (:obj:`str`):
            Path to the distortion folder (containing ``input_file``).
        calc (:obj:`ase.calculators.calculator.Calculator`):
            ASE calculator to use for the relaxation (e.g. from ``_load_mlip_calculator``).
        input_file (:obj:`str`):
            Name of the input structure file within the distortion folder (any format ASE
            can read).
            (Default: "input_structure.xyz", as written by ``snb-generate --code ase``)
        optimiser (:obj:`str`):
            Name of an ``ase.optimize`` optimiser (e.g. "BFGS", "LBFGS", "FIRE").
            (Default: "BFGS")
        fmax (:obj:`float`):
            Force convergence criterion, in eV/Å.
            (Default: 0.05)
        steps (:obj:`int`):
            Maximum number of optimiser steps for this run.
            (Default: 100)
        calc_label (:obj:`str`):
            Label identifying the model used (e.g. "mace:mh-0:omat_pbe"), saved as
            ``atoms.info["calc_label"]`` in ``ase_relaxed.xyz`` and every trajectory frame.
            If an existing ``ase_relaxed.xyz`` or trajectory has a different label, an error
            is raised rather than mixing results from different models. If ``None``, no
            check is done.
            (Default: None)

    Returns:
        :obj:`tuple`: The final energy (eV) and whether the relaxation is converged, as
        ``(energy, converged)``. For a skipped (already converged) folder, these are read
        from its ``ase_relaxed.xyz``.
    """
    folder = Path(path)
    output_file = folder / "ase_relaxed.xyz"
    trajectory_file = folder / "ase_relax_trj.xyz"

    # Path for printing, relative to where the command was run ("./Unperturbed" -> "Unperturbed").
    # When run within the distortion folder itself, use its name rather than "."
    folder_name = os.path.normpath(path)
    if folder_name == ".":
        folder_name = os.path.basename(os.getcwd())

    # Skip folders that are already converged (checks for converged=T flag and fmax)
    if output_file.is_file():
        previous = read(output_file)
        _check_calc_label(previous, calc_label, output_file)
        previous_fmax = np.linalg.norm(previous.get_forces(), axis=1).max()
        # Only warn for runs converged with a looser fmax (unconverged runs are just restarted)
        if previous.info.get("converged") and previous_fmax > fmax:
            warnings.warn(
                f"Old {output_file} has fmax {previous_fmax:.4f}, which is greater than the "
                f"current criterion {fmax}. Rerunning..."
            )
        if previous.info.get("converged") and previous_fmax < fmax:
            print(f"{folder_name} already converged, skipping...")
            return float(previous.get_potential_energy()), True

    # If no converged structure file exists, restart from last trajectory frame
    restarting = trajectory_file.is_file()
    if restarting:
        print(f"Relaxing {folder_name} (restarting from last frame of ase_relax_trj.xyz)...")
        atoms = read(trajectory_file, index=-1)
        _check_calc_label(atoms, calc_label, trajectory_file)
    else:
        print(f"Relaxing {folder_name}...")
        atoms = read(folder / input_file)

    atoms.calc = calc

    if calc_label:
        # Record the model in every frame (and the final structure), so restarts can be checked
        atoms.info["calc_label"] = calc_label

    # load optimisation algorithm
    try:
        opt_algo = getattr(ase.optimize, optimiser)
    except AttributeError:
        raise ValueError(f"""
        Optimiser {optimiser} not found in ASE, see
        https://docs.ase-lib.org/ase/optimize.html#local-optimization for a valid list
        """) from None
    opt = opt_algo(atoms, logfile=folder / "ase_relax.log")

    def write_frame():
        """Append the current structure, energy and forces to the trajectory file."""
        # On restart, step 0 is the final structure of the previous run, which is
        # already the last frame in the file, so don't write it again
        if restarting and opt.nsteps == 0:
            return
        write(trajectory_file, atoms, format="extxyz", append=True, columns=XYZ_COLUMNS)

    # Write a frame at every optimiser step
    opt.attach(write_frame)

    atoms.info["converged"] = bool(opt.run(fmax=fmax, steps=steps))

    write(output_file, atoms, format="extxyz", columns=XYZ_COLUMNS)

    if atoms.info["converged"]:
        status = f"converged after {opt.nsteps} steps"
    else:
        status = f"not converged after {steps} steps"
    print(f"{folder_name}: {status}")
    return float(atoms.get_potential_energy()), atoms.info["converged"]


def relax_all(
    calc,
    path: str = ".",
    input_file: str = "input_structure.xyz",
    optimiser: str = "BFGS",
    fmax: float = 0.05,
    steps: int = 100,
    calc_label: str | None = None,
) -> dict:
    """
    Relax all distortion folders found from ``path`` with an ASE calculator, as done by
    ``snb-run-ase``.

    If ``path`` is a distortion folder (containing ``input_file``), only that folder is
    relaxed. If it is a defect folder, its distortion folders are relaxed. Otherwise, the
    distortion folders of all defect folders in ``path`` are relaxed. Each folder is relaxed
    with ``relax_distortion_folder``, so converged folders are skipped and unconverged ones
    restart from their trajectory.

    Args:
        calc (:obj:`ase.calculators.calculator.Calculator`):
            ASE calculator to use for the relaxations.
        path (:obj:`str`):
            Path to a distortion folder, a defect folder, or the directory containing the
            defect folders.
            (Default: current directory)
        input_file (:obj:`str`):
            Name of the input structure file within each distortion folder.
            (Default: "input_structure.xyz")
        optimiser (:obj:`str`):
            Name of an ``ase.optimize`` optimiser (e.g. "BFGS", "LBFGS", "FIRE").
            (Default: "BFGS")
        fmax (:obj:`float`):
            Force convergence criterion, in eV/Å.
            (Default: 0.05)
        steps (:obj:`int`):
            Maximum number of optimiser steps for each relaxation.
            (Default: 100)
        calc_label (:obj:`str`):
            Label identifying the model used, see ``relax_distortion_folder``.
            (Default: None)

    Returns:
        :obj:`dict`: The final energy (eV) and whether each relaxation is converged, grouped
        by defect folder name, as {defect: {distortion folder: (energy, converged)}}.
        Empty if no distortion folders were found.
    """
    # Work from specified ``path`` as the folder search is relative to the current directory
    with contextlib.chdir(path):
        dist_dirs = _find_ase_distortion_dirs(input_file=input_file)

        if not dist_dirs:
            warnings.warn(
                f"No distortion folders containing `{input_file}` were found in {os.getcwd()}, so "
                f"no relaxations were run. Generate them with `snb-generate --code ase`, and run "
                f"this within (or set `path` to) a distortion folder, a defect folder or the "
                f"directory containing the defect folders."
            )
            return {}

        results = {}
        for dist_dir in dist_dirs:
            energy_and_convergence = relax_distortion_folder(
                dist_dir,
                calc,
                input_file=input_file,
                optimiser=optimiser,
                fmax=fmax,
                steps=steps,
                calc_label=calc_label,
            )

            # assuming standard SnB format (defect/bond_distortion)
            abs_dist_dir = Path(dist_dir).absolute()
            defect_name = abs_dist_dir.parent.name
            distortion_name = abs_dist_dir.name
            if defect_name not in results:
                results[defect_name] = {}
            results[defect_name][distortion_name] = energy_and_convergence
    return results
