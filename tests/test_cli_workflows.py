from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from spinnme.cli import main
from spinnme.configuration import resolve_config, write_config


def test_optional_prep_only_caches_the_supplied_yaml(tmp_path, monkeypatch):
    config = resolve_config('hmi/full_disk', output=str(tmp_path/'run'),
                             bindings={'data_path': str(tmp_path/'data')})
    source = write_config(config, tmp_path/'inversion.yaml')
    before = source.read_bytes()
    calls = []
    module = SimpleNamespace(get_observations=list, train_datasets=[object()],
                             cache_reused=False, cache_manifest=tmp_path/'cache.json')
    def prepare(data, work, **kwargs):
        calls.append((data, work, kwargs))
        return module
    def unexpected(*args, **kwargs):
        pytest.fail('Cache-only prep must not download HMI calibration.')
    monkeypatch.setattr('spinnme.data.cache.load_or_prepare_data_module', prepare)
    monkeypatch.setattr('spinnme.instruments.hmi.transmission.prepare_hmi_transmission_directory', unexpected)
    assert main(['prep', '--config', str(source)]) == 0
    assert calls == [(config['data'], config['work_path'], {'reload': False})]
    assert source.read_bytes() == before
    assert (tmp_path/'run/preparation.json').is_file()
    assert not list((tmp_path/'run').glob('*.yaml'))


def test_rerun_refreshes_exports_on_requested_device(tmp_path, monkeypatch):
    import spinnme
    output = tmp_path / "run"
    output.mkdir()
    (output / "inversion.pme").write_bytes(b"snapshot")
    training_calls, export_calls, load_calls = [], [], []
    monkeypatch.setattr("spinnme.training.runner.run", lambda *args, **kwargs: training_calls.append(kwargs))
    result = SimpleNamespace(write=lambda path, **kwargs: export_calls.append((path, kwargs)))
    snapshot = SimpleNamespace(observations=[{"id": "train_00_000"}], evaluate=lambda *args: result)
    def load(path, **kwargs):
        load_calls.append(kwargs)
        return nullcontext(snapshot)
    monkeypatch.setattr(spinnme, "load", load)
    assert main(["run", "--config", "generic/stokes_cube", "--input", "test.fits", "--output", str(output),
                 "--device", "cpu", "--export", "fits"]) == 0
    assert len(training_calls) == 1
    assert load_calls == [{"device": "cpu"}]
    assert export_calls == [(output / "exports/train_00_000", {"format": "fits", "overwrite": True})]


def test_config_copy_requires_explicit_overwrite(tmp_path):
    path = tmp_path / "custom.yaml"
    assert main(["config", "copy", "generic/stokes_cube", "--output", str(path)]) == 0
    path.write_text("user: edits\n")
    with pytest.raises(SystemExit) as error:
        main(["config", "copy", "generic/stokes_cube", "--output", str(path)])
    assert error.value.code == 2
    assert path.read_text() == "user: edits\n"
    assert main(["config", "copy", "generic/stokes_cube", "--output", str(path), "--overwrite"]) == 0
    assert "train_configs" in path.read_text()


def test_cli_reports_runtime_failures_without_traceback(tmp_path, monkeypatch, capsys):
    def unavailable(*args, **kwargs):
        raise RuntimeError("Device is unavailable")
    monkeypatch.setattr("spinnme.training.runner.run", unavailable)
    with pytest.raises(SystemExit) as error:
        main(["run", "--config", "generic/stokes_cube", "--input", "test.fits", "--output", str(tmp_path)])
    assert error.value.code == 2
    assert "Device is unavailable" in capsys.readouterr().err
