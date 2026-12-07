"""DDP re-entry must reload metadata without repeating parent startup work."""

import pytest

from spinnme.distributed import is_primary_process


@pytest.mark.parametrize('ranks, expected', [({}, True), ({'RANK': '1'}, False),
    ({'LOCAL_RANK': '2', 'SLURM_PROCID': '0'}, False),
    ({'RANK': '0', 'LOCAL_RANK': '3', 'SLURM_PROCID': '0'}, False),
    ({'LOCAL_RANK': '0', 'NODE_RANK': '1'}, False),
    ({'LOCAL_RANK': '0', 'SLURM_PROCID': '4'}, False)])
def test_rank_identity_before_lightning_initializes(monkeypatch, ranks, expected):
    for key in ('RANK', 'LOCAL_RANK', 'NODE_RANK', 'GROUP_RANK', 'SLURM_PROCID', 'SLURM_NODEID', 'JSM_NAMESPACE_RANK'):
        monkeypatch.delenv(key, raising=False)
    for key, value in ranks.items():
        monkeypatch.setenv(key, value)
    assert is_primary_process() is expected
