.. _tutorial_generation:

Structure Generation
=====================

For a brief overview of the CLI operation of `ShakeNBreak`, see the summary GIF in the
`CLI section <https://shakenbreak.readthedocs.io/en/latest/index.html#command-line-interface>`_ of the Welcome page.

For a single defect
-------------------
To generate the distorted structures for a specific defect in a range of charge states, we need to specify the structure
for the bulk material (with ``--bulk`` flag) and the defect structure (``--defect``):

.. code:: bash

    $ snb-generate --bulk bulk_structure.cif --defect vac_1_Cd_POSCAR

Here if you don't specify the charge states, :code:`ShakeNBreak` will use the range from 0 to the defect oxidation
state, with a ``--padding`` (default = 1) on either side (e.g. -3 to +1 for this Cd vacancy). To specify the defect
charge states, we can use ``--min-charge`` and ``--max-charge`` (to specify a range of charge states) or ``--charge``
(for a single charge state):

.. code:: bash

    $ snb-generate --bulk bulk_structure.cif --defect vac_1_Cd_POSCAR --min-charge -2 --max-charge 0

The code will try to automatically identify the defect site in the structure. If the site is not found,
we'll get a warning and we'll need to specify the defect site with the ``--defect-index`` or ``--defect-coords`` flag:

.. code:: bash

    $ snb-generate --bulk bulk_structure.cif --defect vac_1_Cd_POSCAR --min-charge -2 --max-charge 0 --defect-coords 0 0 0 --code VASP

.. NOTE::
    To specify additional distortion parameters, we can use a
    `config.yaml <https://github.com/SMTG-Bham/ShakeNBreak/blob/main/shakenbreak/SnB_input_files/example_generate_config.yaml>`__
    file like the one below and use the ``--config`` flag to specify its path (i.e. ``snb-generate --config ./my_config.yaml``).
    A detailed description of all the parameters is available in the Python API section
    (:ref:`shakenbreak.input.Distortions class <api_input>`).

    .. code:: yaml

        # Example config.yaml file for snb-generate

        # General/Distortion section
        oxidation_states:  # If not specified, the code will determine them
            Cd: 2
            Te: -2
        distortion_increment: 0.1  # Bond distortion increment
        distorted_elements:  # (Default = None, distorts nearest neighbours)
            Cd_i_C3v_Cd2.71:  # Name should match the generated defect folder (doped naming unless ``name`` is set, without charge)
                Cd  # Distort Cd atoms near the Cd interstitial

        # Rattle section
        stdev: 0.25  # Rattle standard deviation (Default = 10% of auto-determined bulk bond length)
        d_min: 2.25  # Displacements that place atoms closer than d_min are penalised. (Default = 80% of auto-determined bulk bond length)
        active_atoms: null  # Atoms to apply rattle displacement to. (Default = all atoms)
        max_attempts: 5000  # Limit for how many attempted rattle moves are allowed a single atom; if this limit is reached an `Exception` is raised
        max_disp: 2.0  # Rattle moves that yields a displacement larger than max_disp will always be rejected. Rarely occurs, mostly used as a safety net
        local_rattle: False  # If True, rattle displacements will tail-off as we more away from the defect site. Not recommended as typically worsens performance.
        seed: 42  # Seed from which rattle random displacements are generated (Default = 100*distortion_factor, e.g. 40 for -60% distortion, 100 for 0% Distortion, 0 for Rattled/Dimer)

        # Code specific section
        # For VASP, we can specify POTCARs like this:
        POTCAR_FUNCTIONAL: PBE  # (Default = PBE)
        POTCAR:
          Sn: Sn_d  # Element matching its POTCAR symbol
          Te: Te
        # For Quantum Espresso, we can specify the pseudopotentials like:
        pseudopotentials:
          Cd: Cd_pbe_v1.uspp.F.UPF
          Te: Te.pbe-n-rrkjus_psl.1.0.0.UPF


.. NOTE::
    By default, :code:`ShakeNBreak` generates input files for the :code:`VASP` code, but this can be controlled with the
    ``--code`` flag. For instance, to use ``CP2K``:

    .. code:: bash

        $ snb-generate --code cp2k --bulk bulk_structure.cif --defect vac_1_Cd_POSCAR --defect-coords 0 0 0


.. TIP::
    To display additional information about the generated distortions we can set the ``--verbose`` flag.

For many defects
-------------------

If instead of a single defect, we are interested in studying many of them,
we can use the ``snb-generate_all`` command. This requires us to specify the path
to the top-level directory containing the defect structures/folders with the ``--defects`` flag
(if not set, it will assume that our defects are located in the current directory).

.. code:: bash

    $ snb-generate_all --bulk bulk_structure.cif --defects defects_folder

By default, the code will look for the structure files
(in ``cif`` or ``POSCAR`` format) present in the specified defects directory or in the immediate subdirectories. For example,
the following directory structures will be parsed correctly:

.. code:: bash

    defects_folder/
        |--- defect_1_POSCAR <-- The code expects the format of the structure files to be CIFs or POSCARSs
        |
        |--- defect_2_POSCAR
        |
        |--- defect_n_POSCAR

.. code:: bash

    defects_folder/
        |--- defect_1/
        |       |--- vac_1_Cd.cif
        |
        |--- defect_2/
        |       |--- POSCAR
        |
        |--- defect_n/
                |---structure.cif

.. NOTE::
    To specify the charge state range for each defect, as well as other optional arguments, we can use a
    `config.yaml <https://github.com/SMTG-Bham/ShakeNBreak/blob/main/shakenbreak/SnB_input_files/example_generate_all_config.yaml>`__ file
    like the one below. A detailed description of all the parameters is available in the
    Python API section (:ref:`shakenbreak.input.Distortions class <api_input>`).

    .. code:: yaml

        # Example config.yaml file for snb-generate_all

        # Defects section: to specify charge states and defect index/frac coords
        defects:
            vac_1_Cd:  # Name should match your defect structure file/folder
                charges: [0, -1, -2]  # List of charge states
                defect_coords: [0.0, 0.0, 0.0]  # Fractional coords for vacancies!
            Int_Cd_2:
                charges: [0, +1, +2]
                defect_index: -1  # Lattice site of the interstitial

        # Distortion section
        distortion_increment: 0.1 # Increment for distortion range
        distorted_elements:  # (Default = None, distorts nearest neighbours)
            Cd_i_C3v_Cd2.71:  # Name should match the generated defect folders (doped naming, without charge), not your structure files/folders
                Cd  # Distort Cd atoms near the Cd interstitial

        # Rattle section
        stdev: 0.25  # Rattle standard deviation (Default = 10% of auto-determined bulk bond length)
        d_min: 2.25  # Displacements that place atoms closer than d_min are penalised. (Default = 80% of auto-determined bulk bond length)
        active_atoms: null  # Atoms to apply rattle displacement to. (Default = all atoms)
        max_attempts: 5000  # Limit for how many attempted rattle moves are allowed a single atom; if this limit is reached an `Exception` is raised
        max_disp: 2.0  # Rattle moves that yields a displacement larger than max_disp will always be rejected. Rarely occurs, mostly used as a safety net
        local_rattle: False  # If True, rattle displacements will tail-off as we more away from the defect site. Not recommended as typically worsens performance.
        seed: 42  # Seed from which rattle random displacements are generated (Default = 100*distortion_factor, e.g. 40 for -60% distortion, 100 for 0% Distortion, 0 for Rattled/Dimer)

        # Code specific section
        # For VASP, we can specify POTCARs like this:
        POTCAR_FUNCTIONAL: PBE  # (Default = PBE)
        POTCAR:
          Sn: Sn_d  # Element matching its POTCAR symbol
          Te: Te
        # For Quantum Espresso, we can specify the pseudopotentials like:
        pseudopotentials:
          Cd: Cd_pbe_v1.uspp.F.UPF
          Te: Te.pbe-n-rrkjus_psl.1.0.0.UPF

The ``generate_all`` command will create a folder for each charged defect in the current directory, each containing
distortion folders with the relaxation input files and structures. If using ``VASP``:

.. code:: bash

    ./
    |--- v_Cd_Td_Te2.83_0/
    |       |--- Unperturbed
    |       |        |--- POSCAR
    |       |        |--- KPOINTS
    |       |        |--- INCAR
    |       |        |--- POTCAR
    |       |
    |       |--- Bond_Distortion_-30.0%
    |       |        |--- POSCAR
    |       |        | ...
    |       | ...
    |
    |
    |--- v_Cd_Td_Te2.83_-1/
            |--- Unperturbed
            |        |--- POSCAR
            |        | ...
            | ...

.. TIP::
    See ``snb-generate_all -h`` or `the CLI docs <https://shakenbreak.readthedocs.io/en/latest/shakenbreak.cli.html#snb-generate-all>`_
    for details on the options available for this command.

Submitting the geometry optimisations
=======================================

Once the input files have been generated, we can submit the geometry optimisations
for a single or all defects using the ``snb-run`` command:

.. code:: bash

    $ snb-run

If ``snb-run`` is run in the top-level directory (i.e. the directory containing the defect folders),
it will loop through all defect folders present and attempt to submit the distortion calculations for
each. Alternatively, it can be run within a single defect folder to just submit the calculations for
that defect.

This assumes the ``SGE`` queuing system (i.e. ``qsub`` = job submission command) for the HPC and a job script name of
``job`` by default, but again can be controlled with the ``--submit-command`` and ``--job-script`` flags
(as well as other options, see ``snb-run -h``). For example, if we are using the ``SLURM`` queuing system and a job
script file name of ``my_job_script.sh``, we would use:

.. code:: bash

    $ snb-run --submit-command sbatch --job-script my_job_script.sh

``snb-run`` can be used to submit the initial geometry optimisation calculations, as well as automatically continuing
and resubmitting calculations that have not yet converged (and handle calculations which have failed) as discussed in
the note below, however it has no knowledge of which jobs are currently in the HPC scheduler queue, so you should avoid
running ``snb-run`` in directories for which you have already submitted jobs, to avoid job duplication.

.. NOTE::
    The ``snb-run`` command has some calculation auto-handling functions built into it. Some of these
    are described in more detail on the `Tips & Tricks <https://shakenbreak.readthedocs
    .io/en/latest/Tips.html>`_ page, and the short summary is:

    - If the calculation is converged (``reached required accuracy`` printed in the VASP ``stdout`` file
      and ``OUTCAR``) or has previously been renamed to ``*High_Energy*``, then ``snb-run`` will
      move on to the next distortion directory. If the calculation is not converged but has done >=50
      ionic steps with the energy changing by less than <2 meV (usually due to very small residual
      forces which are negligible for the ``SnB`` structure-searching step of the defect workflow), this is
      considered converged, is skipped by ``snb-run`` and a note is added to the bottom line of the
      ``OUTCAR`` file.

    - If the calculation is not converged, then ``snb-run`` will automatically save relevant output
      files by copying them and appending the time & date (e.g. ``OUTCAR_12_10_01on21_06_23``), and
      resubmit the calculation to the HPC scheduler. ``snb-run`` will also perform some checks to see if
      the calculation settings should be modified:

        - If poor electronic convergence is observed (all electronic loops hitting the ``NELM`` limit,
          ``ALGO`` will be set to ``All`` in the ``INCAR`` to counteract this.

        - If the calculation is spin-polarised (``ISPIN = 2``), but the magnetisation of each atom is
          <0.01 μB (and the summed absolute values of the magnetisation is <0.1 μB), then ``snb-run``
          automatically sets ``ISPIN = 1`` (i.e. no spin-polarisation) in the ``INCAR`` for the followin
          relaxation, to aid efficiency.

        - If positive energies are encountered after the 5th ionic step, or errors associated with
          extreme forces (``EDDDAV``, ``ZHEGV``, ``CNORMN``, ``ZPOTRF``, ``ZTRTRI``, ``FEXC``) are
          detected, then ``snb-run`` will rename this folder to ``X_High_Energy`` and skip it.

        - If the calculation has not made more than 1 ionic step, and this is detected to be the case for
          multiple previous ``OUTCAR`` files (e.g. ``OUTCAR_12_10_01on21_06_23``), then ``snb-run`` will
          print a warning, advising the user to manually check the origin of poor convergence in this case.

Running geometry optimisations with MLIPs
=========================================
Instead of DFT, the geometry optimisations can be run with machine-learned interatomic potentials (MLIPs)
through `ASE calculators <https://docs.ase-lib.org/ase/calculators/calculators.html>`_. First, generate the distorted structures as ASE input files:

.. code:: bash

    $ snb-generate --bulk bulk_structure.cif --defect defect.cif --code ase

This writes an ``input_structure.xyz`` file to each distortion folder, with the defect charge state
and spin multiplicity (2S+1) stored in ``atoms.info["charge"]`` and ``atoms.info["spin"]``, for use by
charge/spin-aware models.

MACE and NequIP (command line)
------------------------------
For `MACE <https://mace-docs.readthedocs.io>`_ and `NequIP <https://nequip.readthedocs.io>`_ models, the
relaxations can be run directly on the command line with ``snb-run-ase``:

.. code:: bash

    $ snb-run-ase --mlip <mace/nequip> --model <model>

where ``<model>`` is:

- For MACE: the path to a trained model file, or a foundation-model name (e.g. ``small``)
- For NequIP: the path to a **compiled** model, created with ``nequip-compile --target ase``.
  See the `NequIP ASE docs <https://nequip.readthedocs.io/en/latest/integrations/ase.html>`_ for details.

MACE and NequIP are not installed with ``ShakeNBreak``, so need to be installed separately (e.g.
``pip install mace-torch`` or ``pip install nequip``).

Like ``snb-run``, ``snb-run-ase`` can be used to relax the distortions of all defect folders when run in the top-level directory,
or only those of one defect when run within a defect folder (or a single distortion when run within a distortion
folder). The relaxation settings can be set with:

- ``--optimiser``: ASE optimiser to use: ``BFGS`` (default), ``LBFGS`` or ``FIRE``
- ``--fmax``: force convergence criterion, in eV/Å (default: 0.01)
- ``--steps``: maximum number of optimiser steps (default: 300)
- ``--device``: device to run the model on, e.g. ``cpu`` (default) or ``cuda``
- ``--head``: head to use for multihead MACE models (e.g. ``omat_pbe``)

For example:

.. code:: bash

    $ snb-run-ase --mlip mace --model my_model.model --optimiser FIRE --fmax 0.02 --steps 500 --device cuda

The atomic positions are relaxed with a fixed cell, and the final structure and energy are written to
``ase_relaxed.xyz`` in each distortion folder (with every step written to ``ase_relax_trj.xyz``). Converged
distortions are skipped, and unconverged ones restart from the last step of their trajectory, so ``snb-run-ase``
can simply be rerun (e.g. with a larger ``--steps``) until all relaxations have converged. The results can then be
parsed and analysed as usual, with ``--code ase`` (e.g. ``snb-parse --code ase``).

Other MLIPs (Python)
--------------------
Any other MLIP (or other energy calculator) with an
`ASE calculator <https://docs.ase-lib.org/ase/calculators/calculators.html>`_ can be used from Python, by
loading the calculator and passing it to :func:`~shakenbreak.mlip.relax_all`:

.. code:: python

    from shakenbreak.mlip import relax_all

    calc = ...  # ASE calculator for your MLIP of choice

    results = relax_all(
        calc,
        path=".",  # top-level directory, a defect folder or a distortion folder
        optimiser="BFGS",
        fmax=0.01,
        steps=300,
        calc_label="my_mlip",  # optional label saved in each ``ase_relaxed.xyz``
    )

``relax_all`` behaves like ``snb-run-ase`` (finding the distortion folders from ``path``), and returns the final
energy and convergence of each relaxation as ``{defect: {distortion: (energy, converged)}}``. To relax a single
distortion folder, :func:`~shakenbreak.mlip.relax_distortion_folder` can be used instead, which takes the same
relaxation settings and returns ``(energy, converged)``:

.. code:: python

    from shakenbreak.mlip import relax_distortion_folder

    energy, converged = relax_distortion_folder("v_Cd_0/Bond_Distortion_-30.0%", calc, fmax=0.05)

If ``calc_label`` is set and a folder was previously relaxed with a different label, an error is raised rather than
mixing results from different models.
