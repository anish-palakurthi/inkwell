import pytest

from inkwell.cli import main


def test_simulate_prints_text(capsys):
    code = main(["simulate", "hello"])
    out = capsys.readouterr().out.strip()

    assert code == 0
    assert out  # something was decoded


def test_simulate_stats_go_to_stderr(capsys):
    main(["--stats", "simulate", "the cat"])
    captured = capsys.readouterr()

    assert "PipelineStats" in captured.err
    assert "character accuracy" in captured.err
    # The decoded text is on stdout, kept clean for piping.
    assert "PipelineStats" not in captured.out


def test_simulate_record_then_replay_agree(tmp_path, capsys):
    path = tmp_path / "cap.jsonl"

    main(["simulate", "record me", "--record", str(path)])
    recorded = capsys.readouterr().out.strip()

    main(["replay", str(path)])
    replayed = capsys.readouterr().out.strip()

    assert recorded == replayed


def test_simulate_is_reproducible_with_a_seed(capsys):
    main(["simulate", "look here", "--seed", "3"])
    first = capsys.readouterr().out

    main(["simulate", "look here", "--seed", "3"])
    second = capsys.readouterr().out

    assert first == second


def test_replay_missing_file_errors():
    with pytest.raises(FileNotFoundError):
        main(["replay", "/no/such/session.jsonl"])


def test_live_without_bleak_is_a_clean_exit(capsys, monkeypatch):
    """No radio installed should be a message and a non-zero code, not a crash."""
    import builtins

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name.endswith("transport") or name == "bleak":
            raise ImportError("bleak not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)

    code = main(["live"])
    assert code == 2
    assert "unavailable" in capsys.readouterr().err.lower()


def test_no_command_is_an_error():
    with pytest.raises(SystemExit):
        main([])


def test_inject_backend_flag_is_accepted(capsys):
    code = main(["--inject", "buffer", "simulate", "hi"])
    assert code == 0
