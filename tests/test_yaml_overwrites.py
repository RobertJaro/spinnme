"""Named YAML overwrites resolve before any training or filesystem mutation."""

import pytest

from spinnme.cli import main
from spinnme.configuration import list_configs, read_config, substitute_placeholders, write_config


def test_bundled_runs_start_with_named_paths():
    for name in list_configs():
        config = read_config(name)
        assert list(config)[:2] == ['path', 'work_path']
        assert config['path'] == '<<run_path>>'
        assert config['work_path'] == '<<work_path>>'


def test_missing_named_paths_fail_before_running(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as error:
        main(['run', '--config', 'synthetic/circular', '--input', 'test.fits'])
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert '--run_path' in message and '--work_path' in message
    assert not list(tmp_path.iterdir())


def test_recursive_embedded_and_typed_overwrites_are_literal():
    config = {'path': '<<root>>/run', 'nested': ['<<count>>', {'path': '<<root>>/data'}]}
    result = substitute_placeholders(config, {'root': '/tmp/with spaces/$(no_shell)', 'count': 3})
    assert result == {'path': '/tmp/with spaces/$(no_shell)/run',
                      'nested': [3, {'path': '/tmp/with spaces/$(no_shell)/data'}]}
    assert config['path'] == '<<root>>/run'


def test_cli_named_overwrites_and_generic_declared_flags(tmp_path, monkeypatch):
    from spinnme.training import runner
    config = read_config('synthetic/circular')
    config['model']['dim'] = '<<width>>'
    config['data']['train_configs'][0]['data_path'] = '<<stokes_files>>'
    config['data']['valid_config']['data_path'] = '<<stokes_files>>'
    path = write_config(config, tmp_path/'run.yaml')
    captured = []
    monkeypatch.setattr(runner, 'run', lambda config, **kwargs: captured.append(config))
    assert main(['run', '--config', str(path), '--run_path', str(tmp_path/'run'),
                 '--work_path', str(tmp_path/'cache'), '--width', '16',
                 '--stokes_files', '/tmp/with spaces/*.fits']) == 0
    resolved, = captured
    assert resolved['path'] == str(tmp_path/'run')
    assert resolved['work_path'] == str(tmp_path/'cache')
    assert resolved['model']['dim'] == 16
    assert resolved['data']['valid_config']['data_path'] == '/tmp/with spaces/*.fits'
    assert not (tmp_path/'run').exists()


def test_unknown_cli_flag_is_not_a_silent_override(tmp_path):
    with pytest.raises(SystemExit) as error:
        main(['run', '--config', 'synthetic/circular', '--input', 'test.fits',
              '--run_path', str(tmp_path/'run'), '--widht', '16'])
    assert error.value.code == 2
    assert not (tmp_path/'run').exists()
