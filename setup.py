"""This is a setup.py script to install ShakeNBreak."""

from setuptools import find_packages, setup

with open("README.md", encoding="utf-8") as file:
    long_description = file.read()


setup(
    name="shakenbreak",
    version="3.5.0",
    description="Generate and analyse distorted defect structures, to identify ground-state and "
    "metastable defect configurations.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Irea Mosquera-Lois & Seán R. Kavanagh",
    author_email="i.mosquera-lois22@imperial.ac.uk, sk2045@cam.ac.uk",
    maintainer="Irea Mosquera-Lois & Seán R. Kavanagh",
    maintainer_email="i.mosquera-lois22@imperial.ac.uk, sk2045@cam.ac.uk",
    url="https://shakenbreak.readthedocs.io/en/latest/index.html",
    license="MIT",
    license_files=("LICENSE",),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Natural Language :: English",
        "Programming Language :: Python :: 3 :: Only",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "Topic :: Scientific/Engineering :: Chemistry",
        "Topic :: Scientific/Engineering :: Physics",
    ],
    keywords="chemistry pymatgen dft defects structure-searching distortions symmetry-breaking",
    packages=find_packages(),
    python_requires=">=3.12",  # dictated by "doped>=4" requirement (from its mp-api>=0.47 requirement)
    install_requires=[
        "numpy",
        "pymatgen-core>=2026.7.16",  # ROPT fix; https://github.com/materialsproject/pymatgen-core/pull/69
        "pymatgen-analysis-defects",  # requirement set by doped
        "matplotlib>=3.6",
        "ase>=3.23",  #
        "pandas>=1.1.0",
        "seaborn",
        "hiphive>=1.2",  # previous versions require numpy<1.22 and use n_configs, not n_structures
        "monty",
        "click>8.0",
        "importlib_metadata",
        "doped>=4",  # parameter re-ordering in internal doped site matching functions & pmg-core refactor
    ],
    extras_require={
        "tests": [
            "pytest>=7.1.3",
            "pytest-mpl>=0.17.0",
        ],
        "docs": [
            "sphinx",
            "sphinx-book-theme",
            "sphinx_click",
            "sphinx_design",
        ],
        "pdf": [
            "pycairo",
        ],
    },
    # Non-python files (fonts, style sheet, input files) are included via MANIFEST.in:
    include_package_data=True,
    zip_safe=False,
    entry_points={
        "console_scripts": [
            "snb = shakenbreak.cli:snb",
            "snb-generate = shakenbreak.cli:generate",
            "snb-generate_all = shakenbreak.cli:generate_all",
            "snb-run = shakenbreak.cli:run",
            "snb-run-ase = shakenbreak.cli:run_ase",
            "snb-parse = shakenbreak.cli:parse",
            "snb-analyse = shakenbreak.cli:analyse",
            "snb-plot = shakenbreak.cli:plot",
            "snb-regenerate = shakenbreak.cli:regenerate",
            "snb-groundstate = shakenbreak.cli:groundstate",
            "snb-mag = shakenbreak.cli:mag",
            "shakenbreak = shakenbreak.cli:snb",
            "shakenbreak-generate = shakenbreak.cli:generate",
            "shakenbreak-generate_all = shakenbreak.cli:generate_all",
            "shakenbreak-run = shakenbreak.cli:run",
            "shakenbreak-parse = shakenbreak.cli:parse",
            "shakenbreak-analyse = shakenbreak.cli:analyse",
            "shakenbreak-plot = shakenbreak.cli:plot",
            "shakenbreak-regenerate = shakenbreak.cli:regenerate",
            "shakenbreak-groundstate = shakenbreak.cli:groundstate",
            "shakenbreak-mag = shakenbreak.cli:mag",
        ],
    },
    project_urls={
        "Homepage": "https://shakenbreak.readthedocs.io/en/latest/index.html",
        "Documentation": "https://shakenbreak.readthedocs.io/en/latest/index.html",
        "Package": "https://pypi.org/project/shakenbreak/",
        "Repository": "https://github.com/SMTG-Bham/shakenbreak",
    },
)
