"""The shared loop and models A, B and C (Sections 4, 5 and 10): the hash check, the stop rule, the restore of the
best epoch, resume and the model files."""

import shutil

import numpy as np
import pytest
import torch
from conftest import rows
from sklift.metrics import qini_auc_score

from uplift_efin import authors, loop, models, neural


def build(name, x, source_dir):
    if name == "A":
        return neural.builder("A", {"rank": 16, "rank2": 16}, x, source_dir)
    if name == "B":
        return neural.builder("B", {"rank": 16, "standardise": True}, x)
    pytest.importorskip("uplift_ranking")
    return neural.builder("C", {"rank": 16, "alpha": 1.0}, x)


def qini(y, score, w):
    return qini_auc_score(y, score, w)


def scripted(values, seen=None):
    """A metric that returns the given values in turn and keeps the scores it was given."""
    calls = iter(values)

    def metric(y, score, w):
        if seen is not None:
            seen.append(score.copy())
        return next(calls)

    return metric


def test_hash_check_stops_an_edited_file(source_dir, tmp_path):
    shutil.copytree(source_dir / "models", tmp_path / "models")
    module = authors.architecture(tmp_path)
    assert module.EFIN and module.__file__ == str(tmp_path / authors.ARCHITECTURE)
    with open(tmp_path / authors.ARCHITECTURE, "a") as f:
        f.write("\n")
    with pytest.raises(authors.HashMismatch):
        authors.architecture(tmp_path)


def test_settings_and_sizes_of_the_registration(source_dir):
    assert neural.PUBLISHED == {"rank": 128, "rank2": 128, "batch": 2048, "lr": 1e-3, "weight_decay": 1e-3}
    assert neural.OURS == {"rank": 128, "batch": 2048, "lr": 1e-3, "weight_decay": 1e-3, "alpha": 1.0}
    size = lambda m: sum(p.numel() for p in m.parameters())
    assert size(neural.builder("A", neural.PUBLISHED, None, source_dir)()) == 334_916
    assert [size(models.NeuralT(12, h)) for h in (32, 64, 128)] == [1_922, 5_890, 19_970]
    assert (loop.MAX_EPOCHS, loop.PATIENCE, loop.FLOOR, loop.THREADS) == (20, 6, 0.0, 4)


def test_standardisation_matches_the_first_study():
    deep = pytest.importorskip("uplift_ranking.deep")
    x, _, _ = rows(500, 1)
    x[:, 3] = 2.5  # a constant feature: its deviation 0 becomes 1
    mean, sd = neural.standardisation(x, True)
    fitted = deep.Fitted(None, mean, sd, 0, [])
    net = models.NeuralT(12, 16, mean, sd)
    assert torch.equal((loop.tensor(x) - net.mean) / net.sd, fitted.inputs(x))
    assert sd[3] == 1


def test_stop_after_six_epochs_without_a_higher_value():
    train, valid = rows(512, 1), rows(256, 2)
    values = [0.10, 0.12, 0.11, 0.12, 0.05, 0.09, 0.12, 0.10, 0.30]
    _, record = loop.fit(build("B", train[0], None), train, valid, scripted(values), batch=128, lr=1e-3,
                         weight_decay=1e-3, seed=0, threads=1)
    assert record["history"] == values[:8]
    assert record["best_epoch"] == 2


def test_values_count_only_above_zero_as_in_tune_efin():
    train, valid = rows(512, 1), rows(256, 2)
    values = [-0.1, 0.0, -0.05, float("nan"), -0.2, -0.1, 0.5]
    _, record = loop.fit(build("B", train[0], None), train, valid, scripted(values), batch=128, lr=1e-3,
                         weight_decay=1e-3, seed=0, threads=1)
    assert len(record["history"]) == 6 and record["best_epoch"] == 0
    assert neural.value(record) == -0.1  # no value above 0: the last weights stay, with the last value


def test_best_epoch_weights_are_restored():
    train, valid = rows(512, 1), rows(256, 2)
    seen = []
    model, record = loop.fit(build("B", train[0], None), train, valid, scripted([0.1, 0.3, 0.2, 0.25], seen),
                             batch=128, lr=1e-2, weight_decay=1e-3, seed=0, max_epochs=4, threads=1)
    assert record["best_epoch"] == 2 and neural.value(record) == 0.3
    final = neural.score(model, valid[0])
    assert np.array_equal(final, seen[1])
    assert not np.array_equal(final, seen[3])


class Killed(Exception):
    pass


@pytest.mark.parametrize("name", ["A", "B", "C"])
def test_a_killed_fit_resumes_bitwise(name, source_dir, tmp_path):
    train, valid = rows(3000, 3), rows(1000, 4)
    options = dict(batch=256, lr=1e-3, weight_decay=1e-3, seed=1, max_epochs=5, patience=10, threads=1)
    whole, whole_record = loop.fit(build(name, train[0], source_dir), train, valid, qini, **options)
    calls = []

    def dies_in_epoch_3(y, score, w):  # the process dies after training epoch 3, before its checkpoint
        calls.append(1)
        if len(calls) == 3:
            raise Killed
        return qini(y, score, w)

    checkpoint = tmp_path / "fit.pt"
    with pytest.raises(Killed):
        loop.fit(build(name, train[0], source_dir), train, valid, dies_in_epoch_3, checkpoint=checkpoint, **options)
    assert len(torch.load(checkpoint)["record"]["history"]) == 2
    resumed, resumed_record = loop.fit(build(name, train[0], source_dir), train, valid, qini, checkpoint=checkpoint, **options)
    assert resumed_record["history"] == whole_record["history"]
    assert resumed_record["best_epoch"] == whole_record["best_epoch"]
    for (key, a), (_, b) in zip(whole.state_dict().items(), resumed.state_dict().items()):
        assert torch.equal(a, b), key


def test_a_checkpoint_of_another_fit_is_refused(tmp_path):
    train, valid = rows(512, 1), rows(256, 2)
    checkpoint = tmp_path / "fit.pt"
    options = dict(batch=128, lr=1e-3, weight_decay=1e-3, max_epochs=1, threads=1, checkpoint=checkpoint)
    loop.fit(build("B", train[0], None), train, valid, qini, seed=0, **options)
    with pytest.raises(ValueError):
        loop.fit(build("B", train[0], None), train, valid, qini, seed=1, **options)


@pytest.mark.parametrize("name", ["A", "B", "C"])
def test_a_model_file_scores_as_the_fitted_model(name, source_dir):
    train, valid = rows(1000, 5), rows(500, 6)
    config = {"A": {"rank": 16, "rank2": 16}, "B": {"rank": 16, "standardise": True}, "C": {"rank": 16, "alpha": 1.0}}[name]
    config = {**config, "batch": 256, "lr": 1e-3, "weight_decay": 1e-3}
    if name == "C":
        pytest.importorskip("uplift_ranking")
    module, _ = neural.fit(name, config, 0, train, valid, source_dir=source_dir, threads=1)
    thawed = neural.thaw(neural.frozen_bytes(name, config, 0, module), source_dir)
    assert np.array_equal(neural.score(thawed, valid[0]), neural.score(module, valid[0]))
    assert neural.score(module, valid[0]).dtype == np.float64


def test_authors_environment_is_the_registered_one():
    if not torch.__version__.startswith("1.13.1"):
        pytest.skip("checked in the authors' environment")
    assert authors.check()["torch"] == "1.13.1+cpu"
