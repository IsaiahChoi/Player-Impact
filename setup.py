"""Setup configuration for bayesian-player-impact-model."""
from setuptools import setup, find_packages


with open("README.md", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", encoding="utf-8") as fh:
    requirements = [
        line.strip() for line in fh if line.strip() and not line.startswith("#")
    ]

setup(
    name="bayesian-player-impact-model",
    version="0.1.0",
    author="Isaiah Choi",
    author_email="isaiah.j.choi.27@dartmouth.edu",
    description=(
        "Bayesian hierarchical model decomposing NFL team scoring into "
        "player-level and lineup-level effects with Glicko-2 ratings and "
        "betting-market mispricing detection."
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/isaiah-choi/bayesian-player-impact-model",
    packages=find_packages(where=".", include=["src*"]),
    package_dir={"": "."},
    python_requires=">=3.10",
    install_requires=requirements,
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Office/Business :: Financial",
    ],
    entry_points={
        "console_scripts": [
            "bpim-ingest=src.data_ingestion.nfl_pbp:_cli_ingest",
        ]
    },
)
