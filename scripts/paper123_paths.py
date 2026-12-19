#!/usr/bin/env python3
"""Paths of the ensemble records used by the paper123 scripts (2026-12-19).

The full ensembles are deposited as analysis/paper123_ensembles/runs_<tag>.json (with the field "host" removed), because
the published file analysis/eps_cluster_ensemble/runs_band.json of the first data release is a 2000-row extract used for
Table S1. ensemble(tag) returns the deposited file if it exists and the working file of the project otherwise.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def ensemble(tag):
    p = ROOT / f"analysis/paper123_ensembles/runs_{tag}.json"
    return p if p.exists() else ROOT / f"analysis/eps_cluster_ensemble/runs_{tag}.json"
