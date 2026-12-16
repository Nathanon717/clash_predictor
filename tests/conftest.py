"""Keep tiny CPU fits inexpensive and prevent accidental live API calls."""

import os

import pytest
import requests


for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected HTTP request in offline suite")

    monkeypatch.setattr(requests.sessions.Session, "send", forbidden)
    monkeypatch.setenv("CR_API_KEY", "")
