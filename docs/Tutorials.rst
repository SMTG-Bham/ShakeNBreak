.. _tutorials:

Tutorials
===========================================================

Python API
----------
Usage of ShakeNBreak from a Python API is exemplified in the
`SnB Python API Tutorial <https://shakenbreak.readthedocs.io/en/latest/ShakeNBreak_Example_Workflow.html>`_
and `SnB Polarons Tutorial <https://shakenbreak.readthedocs.io/en/latest/ShakeNBreak_Polaron_Workflow.html>`_,
which include:

.. toctree::
   :maxdepth: 2

   ShakeNBreak_Example_Workflow
   ShakeNBreak_Polaron_Workflow


Command line interface (CLI)
----------------------------
Additionally, the core functionality of the code can be accessed through the command line, with the following commands:

1. Generation of distorted structures and/or their relaxation input files:
    * for a specific defect: `snb-generate <https://shakenbreak.readthedocs.io/en/latest/shakenbreak.cli.html#snb-generate>`_
    * for all defects present in a directory: `snb-generate_all <https://shakenbreak.readthedocs.io/en/latest/shakenbreak.cli.html#snb-generate-all>`_
2. Submitting the geometry optimisations to the HPC scheduler:
    `snb-run <https://shakenbreak.readthedocs.io/en/latest/shakenbreak.cli.html#snb-run>`_,
    or running them directly with an MLIP (MACE or NequIP) via ASE:
    `snb-run-ase <https://shakenbreak.readthedocs.io/en/latest/shakenbreak.cli.html#snb-run-ase>`_
3. Parsing of the geometry optimisation results:
    `snb-parse <https://shakenbreak.readthedocs.io/en/latest/shakenbreak.cli.html#snb-parse>`_
4. Analysis of the energies and structural differences between the relaxed configurations:
    `snb-analyse <https://shakenbreak.readthedocs.io/en/latest/shakenbreak.cli.html#snb-analyse>`_
5. Plotting of energy vs distortions to identify what energy lowering reconstructions have been found:
    `snb-plot <https://shakenbreak.readthedocs.io/en/latest/shakenbreak.cli.html#snb-plot>`_
6. Identification of defect species undergoing energy-lowering distortions and test these distortions for the other charge states of the defect
    `snb-regenerate <https://shakenbreak.readthedocs.io/en/latest/shakenbreak.cli.html#snb-regenerate>`_
7. Saving the ground state structures
    `snb-groundstate <https://shakenbreak.readthedocs.io/en/latest/shakenbreak.cli.html#snb-groundstate>`_

All commands are documented in the :ref:`Python API section <cli_commands>`,
and their use is exemplified in the following pages:

.. toctree::
   :maxdepth: 2

   Generation
   Analysis

Getting help
~~~~~~~~~~~~~~~~~~~~~~
Beyond the :ref:`documentation <cli_commands>`, we can get a full list of accepted flags and
their description using the ``--help`` or ``-h`` flag, e.g.:

.. code-block:: bash

    $ snb-generate --help

    Usage: snb-generate [OPTIONS]

      Generate the trial distortions and input files for structure-searching for a
      given defect.

    Options:
      -d, --defect FILE               Path to defect structure  [required]
      -b, --bulk FILE                 Path to bulk structure  [required]
      -c, --charge INTEGER            Defect charge state
      -min, --min-charge INTEGER      Minimum defect charge state for which to
                                      generate distortions
      -max, --max-charge INTEGER      Maximum defect charge state for which to
                                      generate distortions
      -p, --padding INTEGER           If ``--charge`` or ``--min-charge`` &
                                      ``--max-charge`` are not set, defect charges
                                      will be set to the range: 0 - {Defect
                                      oxidation state}, with a ``--padding`` on
                                      either side of this range.
      -idx, --defect-index INTEGER    Index of defect site in defect structure (if
                                      substitution/interstitial) or bulk structure
                                      (if vacancy), in case auto site-matching
                                      fails
      -def-coords, --defect-coords <FLOAT FLOAT FLOAT>...
                                      Fractional coordinates of defect site in
                                      defect structure, in case auto site-matching
                                      fails. In the form 'x y z' (3 arguments)
      --code TEXT                     Code to generate relaxation input files for.
                                      Options: 'VASP', 'CP2K', 'espresso',
                                      'CASTEP', 'FHI-aims', 'ase'.  [default:
                                      VASP]
      -n, --name TEXT                 Defect name for folder and metadata
                                      generation. Defaults to doped scheme (see
                                      tutorials).
      -conf, --config FILE            Config file for advanced distortion
                                      settings. See example in
                                      ``shakenbreak/SnB_input_files/example_generate_config.yaml``
      -inp, --input_file FILE         Input file for the code specified with
                                      ``--code``, with relaxation parameters to
                                      override defaults (e.g. ``INCAR`` for
                                      ``VASP``).
      -v, --verbose / -nv, --non-verbose
                                      Print information about identified defects
                                      and generated distortions. Default (None)
                                      gives medium level verbosity.
      -h, --help                      Show this message and exit.

