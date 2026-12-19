"""Paper table configuration, metric parity and figure checks."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random
from scipy.integrate import trapezoid
from scipy.spatial.distance import cdist

from jumpax import Bridge, bridges, figures, moments, sampling, training
from jumpax.benchmarks import black_scholes, moving_box, protocol, references
from jumpax.metrics import GEOMLOSS_TENSORIZED_DISTANCE_FLOOR, trajectory_mmd


def test_all_published_table_cells_have_matching_configurations_and_references():
    bs = [
        ("black-scholes", 1, (11, 26, 101), None, references.TABLE_1, "1"),
        ("black-scholes", 2, (11, 26, 101), None, references.TABLE_2, "2"),
        ("black-scholes", 1, (11, 26, 101), "no-memory", references.TABLE_S1, "S1"),
        ("black-scholes", 1, (101,), "less-smoothing", references.TABLE_S2, "S2"),
        ("moving-box", 256, (20, 30), None, references.TABLE_S3, "S3"),
    ]
    total = 0
    for dataset, dim, counts, ablation, reference_table, table_id in bs:
        for row, values in reference_table.items():
            for index, n_observed in enumerate(counts):
                configs = protocol.configurations(dataset, dim, n_observed, row, ablation=ablation)
                selected = (
                    [c for c in configs if c.eta_squared == 0.1] if dataset == "moving-box" else configs
                )
                expected = values[-1 if ablation == "less-smoothing" else index]
                for config in selected:
                    assert references.reference(config, ablation) == {
                        "table": table_id,
                        "mmd_mean": expected[0],
                        "reported_spread": expected[1],
                    }
                    assert config.dim == dim
                    assert config.observations == n_observed
                    if dataset == "black-scholes":
                        assert config.max_step == 0.001
                        assert config.memory == (0 if ablation == "no-memory" else 20)
                        assert config.rho_squared == (1e-5 if ablation == "less-smoothing" else 0.001)
                        assert (config.epochs, config.learning_rate) == (
                            (300, 1e-4) if row == "sde-matching" else (500, 1e-5)
                        )
                        assert (config.width, config.depth) == (256, 4)
                    else:
                        assert config.memory == 6 and config.rho_squared == 0.01
                assert {c.eta_squared for c in configs} == (
                    {0.01, 0.1, 1.0}
                    if dataset == "moving-box"
                    else ({1.0} if row == "sde-matching" else {0.1, 0.3, 1.0, 3.0, 10.0})
                )
                assert {c.alpha for c in configs} == (
                    set(np.arange(1, 10) / 10)
                    if row == "superposition"
                    else ({0.0} if row in ("jump", "factorized") else {1.0})
                )
                total += 1
    assert total == 50
    # Table S2's reference-smoothing column repeats the main table.
    assert all(values[0] == references.TABLE_1[row][-1] for row, values in references.TABLE_S2.items())


@pytest.mark.parametrize("dim", [1, 2])
def test_black_scholes_log_increments_and_all_observation_grids(dim):
    key = random.key(710)
    paths = black_scholes.generate(key, 1024, dim)
    assert paths.shape == (1024, 101, dim)
    np.testing.assert_array_equal(np.asarray(paths[0, 0]), [1.0, 10.0][:dim])
    increments = np.diff(np.log(paths), axis=1).reshape(-1, dim)
    drift, volatility = np.array([2.0, -0.2])[:dim], np.array([0.3, 0.1])[:dim]
    np.testing.assert_allclose(increments.mean(0), (drift - 0.5 * volatility**2) / 100, atol=0.0004)
    np.testing.assert_allclose(increments.var(0), volatility**2 / 100, rtol=0.025)
    if dim == 2:
        assert abs(np.corrcoef(increments.T)[0, 1]) < 0.013
    for count in (11, 26, 101):
        data = black_scholes.subsample(random.fold_in(key, count), paths[:8], count)
        assert data.values.shape == (8, count, dim)
        np.testing.assert_array_equal(data.times[:, [0, -1]], np.broadcast_to([0.0, 1.0], (8, 2)))
        np.testing.assert_array_equal(data.values[:, [0, -1]], paths[:8, [0, -1]])
        assert np.all(np.diff(data.times) > 0)
        if count < 101:
            assert not np.array_equal(data.times[0], data.times[1])


def test_moving_box_reflections_observation_masks_and_full_memory():
    key = random.key(84)
    videos = moving_box.generate(key, 256)
    points = np.asarray(moving_box.positions(videos))
    motion = np.diff(points, axis=1)
    assert np.all(np.abs(motion[..., 0]) == 1)
    assert abs(np.mean(motion[..., 1] != 0) - 0.3) < 0.02
    assert moving_box.valid_box_fraction(videos) == 1
    cases = 0
    for positions, steps in zip(points, motion):
        for coord, speed in ((0, 1), (1, 3)):
            last_direction = None
            for pre, delta in zip(positions[:, coord], steps[:, coord]):
                if last_direction is not None and not 1 <= pre + speed * last_direction <= 14:
                    last_direction = -last_direction
                    cases += 1
                if delta:
                    sign = np.sign(delta)
                    if last_direction is not None:
                        assert sign == last_direction
                    last_direction = sign
    assert cases > 10
    for count in (20, 30):
        data = moving_box.subsample(random.fold_in(key, count), videos[:8], count)
        np.testing.assert_array_equal(data.times[:, [0, -1]], np.broadcast_to([0.0, 29.0], (8, 2)))
        assert data.values.shape == (8, count, 256)
        batch = training.sample_batch(key, data, eta=0.4, rho=0.1, memory=6, full_memory=True)
        assert np.all(batch.t >= data.times[:, 5])
        assert np.all(np.diff(batch.ctx.times) > 0)
        np.testing.assert_array_equal(batch.ctx.values.sum(-1), 9)
    raw = jnp.arange(256, dtype=float) ** 2
    result = moving_box.binarize(raw)
    assert result.sum() == 9
    np.testing.assert_array_equal(np.flatnonzero(result), np.arange(247, 256))


def test_metric_matches_independent_energy_with_unequal_counts():
    x = np.array([[[0.0], [0.0]], [[1.0], [0.0]], [[1.0], [0.0]]])
    y = np.array([[[0.0], [1.0]], [[3.0], [1.0]]])
    # The double sum includes diagonal entries and uniform but unequal weights.
    expected = (
        cdist(x[:, :, 0], y[:, :, 0]).mean()
        - 0.5 * cdist(x[:, :, 0], x[:, :, 0]).mean()
        - 0.5 * cdist(y[:, :, 0], y[:, :, 0]).mean()
    )
    np.testing.assert_allclose(trajectory_mmd(x, y, block_size=1), expected)
    floor = GEOMLOSS_TENSORIZED_DISTANCE_FLOOR
    regularized = (
        np.maximum(cdist(x[:, :, 0], y[:, :, 0]), floor).mean()
        - 0.5 * np.maximum(cdist(x[:, :, 0], x[:, :, 0]), floor).mean()
        - 0.5 * np.maximum(cdist(y[:, :, 0], y[:, :, 0]), floor).mean()
    )
    np.testing.assert_allclose(trajectory_mmd(x, y, distance_floor=floor), regularized)
    assert trajectory_mmd(x, x) == 0
    assert trajectory_mmd([[0.0]], [[3.0]]) == 3


def test_metric_matches_geomloss_tensorized_backend():
    torch = pytest.importorskip("torch")
    geomloss = pytest.importorskip("geomloss")
    x = np.array([[[0.0], [0.0]], [[1.0], [0.0]], [[1.0], [0.0]]], dtype=np.float64)
    y = np.array([[[0.0], [1.0]], [[3.0], [1.0]]], dtype=np.float64)
    loss = geomloss.SamplesLoss(loss="energy", backend="tensorized")
    expected = loss(torch.from_numpy(x).flatten(1), torch.from_numpy(y).flatten(1)).item()
    floor = GEOMLOSS_TENSORIZED_DISTANCE_FLOOR
    np.testing.assert_allclose(trajectory_mmd(x, y, distance_floor=floor), expected, rtol=0, atol=1e-12)
    singleton = loss(
        torch.tensor([[0.0]], dtype=torch.float64), torch.tensor([[3.0]], dtype=torch.float64)
    )
    np.testing.assert_allclose(singleton.item(), 3.0 - floor, rtol=0, atol=1e-12)
    np.testing.assert_allclose(trajectory_mmd([[0.0]], [[3.0]], distance_floor=floor), singleton.item())
    assert trajectory_mmd(x, x, distance_floor=floor) == 0


def test_selection_uses_validation_metrics_and_preserves_candidate_and_test_records(monkeypatch):
    for dataset, dim, count, n_seeds in (("black-scholes", 1, 26, 5), ("moving-box", 256, 20, 10)):
        configs = protocol.configurations(dataset, dim, count, "superposition")
        validation_full, test_full = object(), object()
        split = protocol.Splits(None, None, validation_full, test_full)
        seeds = range(n_seeds)
        fit_count = 0
        val_calls, test_calls = [], []

        def score(config):
            return float((config.eta_squared - 0.01) ** 2 + (config.alpha - 0.8) ** 2)

        def fit(config, arg, seed):
            nonlocal fit_count
            assert arg is split
            fit_count += 1
            return protocol.Checkpoint(
                seed, None, None, 4, score(config) if dataset == "black-scholes" else 100.0
            )

        def evaluate(checkpoint, config, key, truth):
            if truth is validation_full:
                val_calls.append(checkpoint.drift)
                return {"mmd": score(config), "valid_box_fraction": 0.99}
            assert truth is test_full
            test_calls.append(checkpoint.drift)
            return {"mmd": 3 + checkpoint.drift}

        monkeypatch.setattr(protocol, "fit", fit)
        monkeypatch.setattr(protocol, "evaluate", evaluate)
        saved = []
        winner, metrics, candidates = protocol.run(
            configs,
            split,
            seeds,
            report_eta_squared=0.1 if dataset == "moving-box" else None,
            save_checkpoint=lambda c, seed, checkpoint: saved.append((c, seed, checkpoint.epoch)),
        )
        assert (winner.eta_squared, winner.alpha) == (0.1, 0.8)
        assert fit_count == len(configs) * n_seeds
        assert [(r["seed"], r["epoch"], r["mmd"]) for r in metrics] == [(s, 4, 3 + s) for s in seeds]
        assert test_calls == list(seeds)
        assert len(val_calls) == (len(configs) * n_seeds if dataset == "moving-box" else 0)
        assert len(candidates) == len(configs)
        assert all(len(records) == n_seeds for _, records in candidates)
        assert saved == [(winner, s, 4) for s in seeds]


def test_best_epoch_uses_heldout_mmd(monkeypatch):
    config = replace(
        protocol.configurations("black-scholes", 1, 11, "diffusion", ablation="no-memory")[0],
        epochs=3,
        batch_size=2,
        width=4,
    )
    split = protocol.make_splits(config, 9, (2, 2, 2))
    observed = []

    def evaluate(candidate, settings, key, truth):
        assert truth is split.validation_full
        observed.append(candidate.epoch)
        return {"mmd": {1: 1.2, 2: 0.3, 3: 0.9}[candidate.epoch]}

    monkeypatch.setattr(protocol, "evaluate", evaluate)
    best = protocol.fit(config, split, 12)
    assert observed == [1, 2, 3] and best.epoch == 2 and best.validation == 0.3


def test_figure_alignments_and_bridge_fields(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = np.array([0.0, 0.4, 1.0])
    b = Bridge(0.0, 1.0, jnp.array([0.0]), jnp.array([1.0]), 0.6, 0.4)
    x = jnp.array([[0.0], [0.2], [1.2]])
    path = sampling.IntervalPath(times, x, np.array([False, True]))
    axis = figures.plot_bridge(path, b)
    line = axis.lines[-1]
    np.testing.assert_allclose(line.get_xdata(), [0, 0.4, 1, 1])
    np.testing.assert_allclose(line.get_ydata(), [0, 0.2, 0.2, 1.2])
    coordinate = np.linspace(-4.0, 5.0, 1001)
    fig = figures.plot_bridge_fields(times, coordinate, b, path=path)
    drift, rate, destination = [np.asarray(a.collections[0].get_array()) for a in fig.axes[:3]]
    ix = 650
    for col, t in enumerate(times):
        pos = jnp.array([coordinate[ix]])
        np.testing.assert_allclose(drift[ix, col], bridges.diffusion_drift(t, pos, b)[0])
        np.testing.assert_allclose(rate[ix, col], bridges.jump_rate(t, pos, b))
        np.testing.assert_allclose(
            destination[ix, col], bridges.destination_density(t, pos, b, moments.jump_1d(t, b)[0])
        )
    np.testing.assert_allclose(trapezoid(destination, coordinate, axis=0), 1, atol=6e-5)
    observed = training.pad_observations([([0.0, 1.0], [[0.0], [1.2]])])
    axis = figures.plot_black_scholes(
        times, x[None], observed=observed, jumped=path.jumped[None], bridge_times=[0.0, 1.0]
    )
    np.testing.assert_array_equal(
        np.asarray(axis.collections[0].get_offsets()), [[0.0, 0.0], [1.0, 1.2]]
    )
    assert [tuple(l.get_xdata()) for l in axis.lines[-2:]] == [(0.0, 0.0), (1.0, 1.0)]
    truth = np.asarray(moving_box.generate(random.key(13), 1))[0]
    raw = truth + 0.1
    binarized = np.asarray(jax.vmap(moving_box.binarize)(raw.reshape(30, 256))).reshape(30, 16, 16)
    movie = figures.plot_moving_box(
        np.stack([truth, raw, binarized]), frames=(0, 29), labels=("Truth", "Raw", "Binary")
    )
    for panel, image in zip(
        movie.axes, np.stack([truth, raw, binarized])[:, [0, 29]].reshape(-1, 16, 16)
    ):
        np.testing.assert_array_equal(panel.images[0].get_array(), image)
    movie.savefig(tmp_path / "figure.png")
    assert (tmp_path / "figure.png").stat().st_size > 0
    plt.close("all")


def test_moving_box_checkpoints_use_heldout_training_objective(monkeypatch):
    config = replace(
        protocol.configurations("moving-box", 256, 20, "diffusion")[0], epochs=3, batch_size=2, width=4
    )
    split = protocol.make_splits(config, 14, (2, 2, 2))
    scores = iter([2.1, 0.8, 1.2])
    calls = []

    def update(model, state, batch, key, optimizer, settings):
        return model, state, 0.0

    def heldout(model, observations, key, settings):
        assert observations is split.validation
        assert settings is config
        calls.append(model.mode)
        return next(scores)

    def forbidden(*args, **kwargs):
        pytest.fail("Moving-box checkpoint selection should use the held-out matching loss")

    monkeypatch.setattr(protocol, "_update", update)
    monkeypatch.setattr(protocol, "_loss", heldout)
    monkeypatch.setattr(protocol, "evaluate", forbidden)
    best = protocol.fit(config, split, 17)
    assert calls == ["drift", "drift", "drift"]
    assert best.epoch == 2 and best.validation == 0.8
