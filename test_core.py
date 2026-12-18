import io

import numpy as np
import pandas as pd

from euromillions_core import (
    GridGenerator,
    HistoryIndex,
    analyze_historical_performance,
    historical_keys,
    pair_matrix,
    popularity_penalty,
    read_table,
    uniformity_test,
)


def make_draws(n=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        nums = sorted(rng.choice(range(1, 51), 5, replace=False).tolist())
        stars = sorted(rng.choice(range(1, 13), 2, replace=False).tolist())
        rows.append([pd.Timestamp("2017-01-03") + pd.Timedelta(days=3 * i), *nums, *stars])
    return pd.DataFrame(rows, columns=["date", "n1", "n2", "n3", "n4", "n5", "s1", "s2"])


def test_excel_import():
    buffer = io.BytesIO()
    make_draws(10).to_excel(buffer, index=False)
    frame = read_table(buffer.getvalue(), "historique.xlsx")
    assert len(frame) == 10


def test_historical_keys_match_grid_format():
    draws = make_draws(5)
    row = draws.iloc[0]
    key = tuple(sorted(row[["n1", "n2", "n3", "n4", "n5"]])) + tuple(sorted(row[["s1", "s2"]]))
    assert key in historical_keys(draws)


def test_pair_matrix_symmetric_and_total():
    draws = make_draws()
    m = pair_matrix(draws, ["n1", "n2", "n3", "n4", "n5"], range(1, 51))
    assert (m.values == m.values.T).all()
    assert m.values.sum() == len(draws) * 10 * 2  # 10 paires par tirage


def test_perfect_match_detected():
    draws = make_draws(20)
    row = draws.iloc[7]
    grid = {f"Numéro {i}": row[f"n{i}"] for i in range(1, 6)}
    grid.update({f"Étoile {i}": row[f"s{i}"] for i in range(1, 3)})
    result = analyze_historical_performance(grid, draws, HistoryIndex(draws))
    assert result["Tirages avec 5 numéros + 2 étoile(s)"] >= 1


def test_uniformity_random_draws_not_rejected():
    assert uniformity_test(make_draws(2000), ["n1", "n2", "n3", "n4", "n5"], 50)["p-valeur"] > 0.001


def test_popularity_prefers_high_numbers():
    assert popularity_penalty([1, 2, 3, 4, 5], [1, 2]) > popularity_penalty([33, 38, 41, 46, 49], [10, 12])


def test_anti_share_grid_is_less_popular():
    draws = make_draws(300)
    gen = GridGenerator(draws, rng=np.random.default_rng(1))
    last = [1, 2, 3, 4, 5]
    normal = np.mean([popularity_penalty(g[:5], g[5:], last) for g in (gen.grid() for _ in range(200))])
    anti = [gen.anti_share_grid(last_draw=last, candidates=50) for _ in range(30)]
    assert all(len(set(g[:5])) == 5 and len(set(g[5:])) == 2 for g in anti)
    assert np.mean([popularity_penalty(g[:5], g[5:], last) for g in anti]) < normal
