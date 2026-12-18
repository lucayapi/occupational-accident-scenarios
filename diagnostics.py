"""Reproducible checks on the frozen 1,939 x 119 representation.

Run with numpy, pandas and scipy (no GPU). No annotation is simulated.
The model-level validation is conditional on the full-corpus component dictionary.
"""

from __future__ import annotations
import argparse
import itertools
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.sparse import csr_matrix
from scipy.stats import beta

import network_analysis as original_bn
from theme_dictionary import model as tdm


def read_data(source):
    matrix = pd.read_csv(
        source / "accident_factor_matrix.csv", dtype={"accident_id": str}
    ).set_index("accident_id")
    dictionary = pd.read_csv(source / "factor_dictionary.csv").set_index("factor_id")
    if not matrix.index.is_unique or matrix.index.hasnans:
        raise ValueError("The matrix needs unique, nonmissing accident IDs.")
    if len(matrix) < 5 or matrix.shape[1] == 0 or not np.isin(matrix, [0, 1]).all():
        raise ValueError(
            "Expected a binary matrix with at least five rows and one column."
        )
    if not dictionary.index.is_unique or set(dictionary.index) != set(matrix.columns):
        raise ValueError("The dictionary and matrix must have the same component IDs.")
    if not dictionary.role.isin(["A0", "A1", "B", "C"]).all():
        raise ValueError("Unknown component role.")
    return matrix, dictionary.loc[matrix.columns]


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def fit_bn_fast(x, names, roles, dmax=2):
    """Exhaustive local BIC; vectorised sufficient counts for ALL parent sets."""
    n, p = x.shape
    z = x.astype(float)
    single = z.sum(0)
    pair = z.T @ z
    parents = {}
    scores = []
    order = {"A0": 0, "A1": 1, "B": 2, "C": 3}
    for child in range(p):
        eligible = sorted(
            [j for j in range(p) if order[roles[j]] < order[roles[child]]],
            key=lambda j: names[j],
        )
        opts = [()] + [(j,) for j in eligible] if dmax >= 1 else [()]
        if dmax >= 2:
            opts += list(itertools.combinations(eligible, 2))
        totals = [np.array([n])]
        positives = [np.array([single[child]])]
        for j in eligible if dmax >= 1 else []:
            totals.append(np.array([n - single[j], single[j]]))
            positives.append(np.array([single[child] - pair[child, j], pair[child, j]]))
        costs = []

        def bic(total, present, q):
            absent = total - present
            ll = np.sum(
                xlogy(
                    present,
                    np.divide(
                        present, total, out=np.zeros_like(present), where=total > 0
                    ),
                )
                + xlogy(
                    absent,
                    np.divide(
                        absent, total, out=np.zeros_like(absent), where=total > 0
                    ),
                ),
                axis=-1,
            )
            return -2 * ll + (2**q) * np.log(n)

        costs.extend(
            float(bic(t, k, len(o))) for o, t, k in zip(opts, totals, positives)
        )
        if dmax >= 2 and len(eligible) > 1:
            zz = z[:, eligible]
            triple = (zz * z[:, child, None]).T @ zz
            a, b = np.triu_indices(len(eligible), 1)
            ja = np.array(eligible)[a]
            jb = np.array(eligible)[b]
            nab = pair[ja, jb]
            n1 = single[ja]
            n2 = single[jb]
            kab = triple[a, b]
            k1 = pair[child, ja]
            k2 = pair[child, jb]
            t = np.stack([n - n1 - n2 + nab, n1 - nab, n2 - nab, nab], axis=1)
            k = np.stack(
                [single[child] - k1 - k2 + kab, k1 - kab, k2 - kab, kab], axis=1
            )
            costs.extend(bic(t, k, 2).tolist())
        best = min(
            range(len(opts)),
            key=lambda i: (costs[i], len(opts[i]), tuple(names[j] for j in opts[i])),
        )
        parents[names[child]] = tuple(names[j] for j in opts[best])
        ranked = sorted(costs)
        scores.append(
            dict(
                factor_id=names[child],
                BIC=costs[best],
                gap_to_next=ranked[1] - ranked[0] if len(ranked) > 1 else None,
            )
        )
    return parents, pd.DataFrame(scores)


def log_predict(x, names, parents, cpts):
    ix = {v: i for i, v in enumerate(names)}
    out = np.zeros(len(x))
    for name in names:
        prob = np.array(
            [cpts[(name, tuple(int(row[ix[p]]) for p in parents[name]))] for row in x]
        )
        out += np.where(x[:, ix[name]] == 1, np.log(prob), np.log1p(-prob))
    return out


def exact_query(names, parents, cpts, present, max_cells=2**22):
    """Variable elimination; evidence is joint presence, allowing other components."""
    values = present if isinstance(present, dict) else {v: 1 for v in present}
    relevant = set(values)
    todo = list(values)
    while todo:
        for parent in parents[todo.pop()]:
            if parent not in relevant:
                relevant.add(parent)
                todo.append(parent)
    evidence = set(values)
    factors = []
    for node in sorted(relevant):
        scope = tuple(parents[node]) + (node,)
        arr = np.empty((2,) * len(scope))
        for vals in itertools.product((0, 1), repeat=len(scope)):
            pr = cpts[(node, vals[:-1])]
            arr[vals] = pr if vals[-1] else 1 - pr
        slices = tuple(values[v] if v in evidence else slice(None) for v in scope)
        factors.append((tuple(v for v in scope if v not in evidence), arr[slices]))

    def multiply(group):
        scope = tuple(sorted(set().union(*(set(s) for s, a in group))))
        if 2 ** len(scope) > max_cells:
            raise RuntimeError("Exact query exceeds declared factor budget")
        arr = np.ones((2,) * len(scope))
        for s, a in group:
            target = [v for v in scope if v in s]
            if s:
                a = np.transpose(a, [s.index(v) for v in target])
            arr = arr * np.asarray(a).reshape(tuple(2 if v in s else 1 for v in scope))
        return scope, arr

    variables = relevant - evidence
    while variables:
        v = min(
            variables,
            key=lambda v: (
                len(set().union(*(set(s) for s, a in factors if v in s))),
                v,
            ),
        )
        group = [f for f in factors if v in f[0]]
        factors = [f for f in factors if v not in f[0]]
        scope, arr = multiply(group)
        axis = scope.index(v)
        factors.append((tuple(w for w in scope if w != v), arr.sum(axis=axis)))
        variables.remove(v)
    return float(multiply(factors)[1])


def verify_bn():
    rows = []
    for kind in ["all_states", "empty_cells"]:
        x = np.tile(
            np.array(list(itertools.product((0, 1), repeat=4)), dtype=np.int8), (3, 1)
        )
        if kind == "empty_cells":
            x = x[(x[:, 0] + x[:, 1]) < 2]
        names = list("abcd")
        roles = dict(zip(names, ["A0", "A1", "B", "C"]))
        matrix = pd.DataFrame(x, columns=names)
        ours, scores = fit_bn_fast(x, names, list(roles.values()))
        parent, _, _ = original_bn.fit_exact_bn(matrix, roles, 2)
        options = [
            [
                q
                for k in range(min(j, 2) + 1)
                for q in itertools.combinations(names[:j], k)
            ]
            for j in range(4)
        ]
        all_scores = [
            sum(
                original_bn._local_score(x, names, c, ps)[1]
                for c, ps in zip(names, choice)
            )
            for choice in itertools.product(*options)
        ]
        assert len(all_scores) == 56
        assert abs(min(all_scores) - scores.BIC.sum()) < 1e-8
        assert ours == parent
        cpts, _ = original_bn.cpt_jeffreys(matrix, ours)
        exhaustive = 0
        for vals in itertools.product((0, 1), repeat=4):
            if vals[3] != 1:
                continue
            exhaustive += np.exp(log_predict(np.array([vals]), names, ours, cpts)[0])
        assert abs(exhaustive - exact_query(names, ours, cpts, ["d"])) < 1e-10
        rows.append(
            dict(
                case=kind,
                graphs=56,
                exhaustive_BIC=min(all_scores),
                local_BIC=float(scores.BIC.sum()),
                query_error=abs(exhaustive - exact_query(names, ours, cpts, ["d"])),
            )
        )
    return rows


def run_bn(matrix, dictionary, scenarios, out):
    names = list(matrix)
    roles = dictionary.role.tolist()
    x = matrix.to_numpy(dtype=np.int8)
    save_json(out / "bn_small_graph_checks.json", verify_bn())
    begin = time.monotonic()
    parents, scores = fit_bn_fast(x, names, roles)
    scores.to_csv(out / "bn_local_scores.csv", index=False)
    save_json(out / "bn_parents.json", parents)
    cpts, cells = original_bn.cpt_jeffreys(matrix, parents)
    ci = beta.ppf(
        [0.025, 0.975],
        cells.n_present.to_numpy()[:, None] + 0.5,
        (cells.n - cells.n_present).to_numpy()[:, None] + 0.5,
    )
    cells["lower95"] = ci[:, 0]
    cells["upper95"] = ci[:, 1]
    cells["label"] = cells.factor_id.map(dictionary.llm_label)
    cells.to_csv(out / "bn_cpts_intervals.csv", index=False)
    scenario_results = []
    for row in scenarios:
        ids = row
        count = int(matrix[ids].all(axis=1).sum())
        scenario_results.append(
            dict(
                ids=json.dumps(ids),
                labels=" + ".join(dictionary.loc[ids, "llm_label"]),
                observed_count=count,
                p_observed=count / len(x),
                p_bn_exact=exact_query(names, parents, cpts, ids),
            )
        )
    folds = np.empty(len(x), dtype=int)
    for f, idx in enumerate(
        np.array_split(np.random.default_rng(42).permutation(len(x)), 5)
    ):
        folds[idx] = f
    pd.DataFrame({"accident_id": matrix.index, "fold": folds}).to_csv(
        out / "cv_folds.csv", index=False
    )
    logs = []
    predictions = []
    foldrows = []
    for f in range(5):
        train = matrix.iloc[np.flatnonzero(folds != f)]
        test = x[folds == f]
        pp, _ = fit_bn_fast(train.to_numpy(dtype=np.int8), names, roles)
        cc, _ = original_bn.cpt_jeffreys(train, pp)
        independent = {v: () for v in names}
        ic, _ = original_bn.cpt_jeffreys(train, independent)
        ll = log_predict(test, names, pp, cc)
        il = log_predict(test, names, independent, ic)
        for aid, a, b in zip(matrix.index[folds == f], ll, il):
            logs.append(
                dict(
                    accident_id=aid,
                    fold=f,
                    log_bn=a,
                    log_independent=b,
                    difference=a - b,
                )
            )
        for j, row in enumerate(scenarios):
            ids = row
            pb = exact_query(names, pp, cc, ids)
            pi = exact_query(names, independent, ic, ids)
            observed = (
                matrix.iloc[np.flatnonzero(folds == f)][ids]
                .all(axis=1)
                .to_numpy(dtype=int)
            )
            for aid, y in zip(matrix.index[folds == f], observed):
                predictions.append(
                    dict(
                        accident_id=aid,
                        fold=f,
                        scenario=j,
                        y=int(y),
                        p_bn=pb,
                        p_independent=pi,
                        brier_bn=(y - pb) ** 2,
                        brier_independent=(y - pi) ** 2,
                    )
                )
        foldrows.append(
            dict(
                fold=f,
                n_train=len(train),
                n_test=len(test),
                edges=sum(map(len, pp.values())),
                log_bn=float(ll.mean()),
                log_independent=float(il.mean()),
                difference=float((ll - il).mean()),
            )
        )
        print(f"BN CV fold {f+1}/5 complete", flush=True)
    pd.DataFrame(logs).to_csv(out / "cv_log_scores.csv", index=False)
    pd.DataFrame(foldrows).to_csv(out / "cv_by_fold.csv", index=False)
    pred = pd.DataFrame(predictions)
    pred.to_csv(out / "cv_scenario_predictions.csv", index=False)
    for j, row in enumerate(scenario_results):
        part = pred[pred.scenario == j]
        row.update(
            p_bn_oof=float(part.p_bn.mean()),
            p_independent_oof=float(part.p_independent.mean()),
            brier_bn=float(part.brier_bn.mean()),
            brier_independent=float(part.brier_independent.mean()),
        )
    pd.DataFrame(scenario_results).to_csv(out / "scenario_validation.csv", index=False)
    differences = np.array([r["difference"] for r in logs])
    rng = np.random.default_rng(20261216)
    # Conditional descriptive resampling of saved OOF scores, not a fully refitted CV interval.
    boot = np.array(
        [
            rng.choice(differences, len(differences), replace=True).mean()
            for _ in range(2000)
        ]
    )
    summary = dict(
        n=len(x),
        p=len(names),
        edges=sum(map(len, parents.values())),
        full_BIC=float(scores.BIC.sum()),
        log_bn=float(np.mean([r["log_bn"] for r in logs])),
        log_independent=float(np.mean([r["log_independent"] for r in logs])),
        mean_log_gain=float(differences.mean()),
        conditional_oof_resampling_interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        brier_bn=float(pred.brier_bn.mean()),
        brier_independent=float(pred.brier_independent.mean()),
        seconds=time.monotonic() - begin,
    )
    save_json(out / "bn_validation_summary.json", summary)
    print(summary, flush=True)


class FastTDM:
    """Vectorised evaluation of the SAME enumerated maximal-theme groups.

    Optional proper subthemes are integrated analytically, as in vendor code.
    No approximation or extra group truncation is introduced.
    """

    def __init__(self, observations, themes, k):
        compiled = tdm.compile_observations(observations, themes, k, 250000, 5000000)
        mr = []
        mc = []
        pr = []
        pc = []
        starts = []
        group_obs = []
        row = 0
        self.obs = observations
        self.n = sum(f for b, f in observations)
        self.m = len(themes)
        for oi, obs in enumerate(compiled):
            for comp in obs.components:
                starts.append(row)
                group_obs.append(oi)
                for group in comp.groups:
                    for j in group.maximal:
                        mr.append(row)
                        mc.append(j)
                    for j in group.proper:
                        pr.append(row)
                        pc.append(j)
                    row += 1
        self.M = csr_matrix((np.ones(len(mr)), (mr, mc)), shape=(row, len(themes)))
        self.P = csr_matrix((np.ones(len(pr)), (pr, pc)), shape=(row, len(themes)))
        self.starts = np.array(starts, dtype=int)
        self.group_obs = np.array(group_obs, dtype=int)
        self.counts = np.diff(np.r_[self.starts, row])
        self.frequency = np.array([f for b, f in observations])
        self.row_frequency = np.repeat(self.frequency[self.group_obs], self.counts)
        self.groups = row
        self.compiled = compiled

    def evaluate(self, theta):
        absent = np.log1p(-theta)
        odds = np.log(theta) - absent
        inc = self.M @ odds - self.P @ absent
        maxima = np.maximum.reduceat(inc, self.starts)
        expo = np.exp(inc - np.repeat(maxima, self.counts))
        norm = maxima + np.log(np.add.reduceat(expo, self.starts))
        weights = np.exp(inc - np.repeat(norm, self.counts))
        post_sum = (
            np.asarray(self.M.T @ (weights * self.row_frequency)).ravel()
            + theta * np.asarray(self.P.T @ (weights * self.row_frequency)).ravel()
        )
        logp = np.full(len(self.obs), absent.sum())
        np.add.at(logp, self.group_obs, norm)
        return float(self.frequency @ logp), post_sum, logp

    def fit(self, theta, max_iter=3000, tol=1e-8):
        theta = np.clip(theta, 1e-12, 1 - 1e-12)
        last = -np.inf
        stable = 0
        trace = []
        for it in range(max_iter):
            ll, expected, _ = self.evaluate(theta)
            trace.append(ll)
            if ll < last - 1e-7:
                raise ArithmeticError("EM decrease")
            change = (ll - last) / max(1, abs(last)) if np.isfinite(last) else np.inf
            stable = stable + 1 if change < tol else 0
            theta = np.clip(expected / self.n, 1e-12, 1 - 1e-12)
            last = ll
            if stable >= 3:
                return theta, self.evaluate(theta)[0], trace
        raise RuntimeError("EM convergence limit")


def run_tdm(matrix, published, out):
    names = list(matrix)
    ix = {v: i for i, v in enumerate(names)}
    x = matrix.to_numpy(dtype=np.int8)
    baskets = [tuple(map(int, np.flatnonzero(row))) for row in x]
    observations = tdm.unique_baskets(baskets)
    items = [(j,) for j in range(len(names))] + [
        tuple(sorted(ix[v] for v in r)) for r in published
    ]
    themes = [tdm.Theme(t, int(x[:, list(t)].all(axis=1).sum())) for t in items]
    engine = FastTDM(observations, themes, 3)
    init = np.array([t.support / len(x) * 0.25 for t in themes])
    # Independent agreement with the original implementation, not a mirrored test.
    a = engine.evaluate(init)
    b = tdm.expectation(engine.compiled, themes, init, 3, 250000, 1)
    assert abs(a[0] - b[0]) < 1e-7 and np.allclose(a[1], b[1], atol=1e-8)
    print(
        f"TDM final dictionary: {len(themes)} themes, {engine.groups} groups; vendor agreement verified",
        flush=True,
    )
    solutions = []
    theta_solutions = []
    rng = np.random.default_rng(42)
    for i, scale in enumerate([0.1, 0.25, 0.5, 1.0, 1.5]):
        initial = np.clip(
            np.array([t.support / len(x) * scale for t in themes]), 1e-8, 1 - 1e-8
        )
        th, ll, trace = engine.fit(initial)
        theta_solutions.append(th)
        pd.DataFrame(
            {"iteration": range(1, len(trace) + 1), "criterion": trace}
        ).to_csv(out / f"tdm_trace_start{i+1}.csv", index=False)
        solutions.append(
            dict(start=i + 1, scale=scale, criterion=ll, iterations=len(trace))
        )
        print(f"TDM start {i+1}/5: {ll:.8f}, {len(trace)} iterations", flush=True)
    best = int(np.argmax([s["criterion"] for s in solutions]))
    theta = theta_solutions[best]
    ll, _, local = engine.evaluate(theta)
    pd.DataFrame(solutions).to_csv(out / "tdm_multistart.csv", index=False)
    catalogue = pd.DataFrame(
        [
            dict(
                ids=json.dumps([names[j] for j in t.items]),
                size=len(t.items),
                support=t.support,
                theta=float(th),
            )
            for t, th in zip(themes, theta)
        ]
    )
    catalogue.to_csv(out / "tdm_final_refit.csv", index=False)
    full = FastTDM(observations, themes, len(themes))
    full_ll, _, full_logp = full.evaluate(theta)
    pd.DataFrame(
        [
            dict(
                basket=json.dumps([names[j] for j in b]),
                count=f,
                log_restricted=float(lk),
                log_full=float(lf),
                local_log_loss=float(lf - lk),
                rho=float(np.exp(lk - lf)),
            )
            for (b, f), lk, lf in zip(observations, local, full_logp)
        ]
    ).to_csv(out / "tdm_local_truncation.csv", index=False)
    # The singletons cannot make the maximal overlap exceed one, so only
    # multi-component activations are needed to measure rejection for K>=1.
    multi = [set(t.items) for t in themes if len(t.items) > 1]
    mt = theta[len(names) :]
    inclusion = np.array([[a < b for b in multi] for a in multi])
    incidence = np.array(
        [[j in a for j in range(len(names))] for a in multi], dtype=np.int16
    )
    nmc = 200000
    rejected = np.zeros(3, dtype=int)
    for start in range(0, nmc, 10000):
        active = rng.random((min(10000, nmc - start), len(multi))) < mt
        maximal = active & ~(active.astype(np.int16) @ inclusion.T.astype(np.int16) > 0)
        overlap = (maximal.astype(np.int16) @ incidence).max(axis=1)
        rejected += np.array([(overlap > k).sum() for k in (1, 2, 3)])
    mass = []
    for k, r in zip((1, 2, 3), rejected):
        lower = 0 if r == 0 else float(beta.ppf(0.025, r, nmc - r + 1))
        upper = 1 if r == nmc else float(beta.ppf(0.975, r + 1, nmc - r))
        mass.append(
            dict(
                K=k,
                rejected=int(r),
                draws=nmc,
                excluded_mass=float(r / nmc),
                lower95=lower,
                upper95=upper,
            )
        )
    pd.DataFrame(mass).to_csv(out / "tdm_excluded_mass.csv", index=False)
    deletions = []
    for j in range(len(names), len(themes)):
        frozen = theta.copy()
        frozen[j] = 1e-12
        fixed_loss = ll - engine.evaluate(frozen)[0]
        retained = [t for k, t in enumerate(themes) if k != j]
        reduced = FastTDM(observations, retained, 3)
        _, rl, trace = reduced.fit(np.delete(theta, j))
        profile_loss = ll - rl
        deletions.append(
            dict(
                ids=catalogue.iloc[j].ids,
                theta=float(theta[j]),
                frozen_loss=fixed_loss,
                refitted_loss=profile_loss,
                threshold=0.5 * np.log(len(x)),
                retained_fixed=bool(fixed_loss >= 0.5 * np.log(len(x))),
                retained_refitted=bool(profile_loss >= 0.5 * np.log(len(x))),
                iterations=len(trace),
            )
        )
        pd.DataFrame(deletions).to_csv(out / "tdm_deletions.csv", index=False)
        print(
            f"TDM deletion {j-len(names)+1}/{len(published)}: frozen={fixed_loss:.4f}, refitted={profile_loss:.4f}",
            flush=True,
        )
    save_json(
        out / "tdm_diagnostics_summary.json",
        dict(
            dictionary="published final dictionary, NOT a new candidate search",
            themes=len(themes),
            criterion=ll,
            criterion_per_report=ll / len(x),
            full_log_likelihood_same_theta=full_ll,
            maximum_local_log_loss=float(np.max(full_logp - local)),
            sum_local_log_loss=float(sum((full_logp - local) * engine.frequency)),
            vendor_criterion_error=abs(a[0] - b[0]),
            starts=solutions,
            mass=mass,
        ),
    )


def run_extra(matrix, dictionary, scenarios, themes, out):
    names = list(matrix)
    roles = dictionary.role.tolist()
    x = matrix.to_numpy(dtype=np.int8)
    parents = {
        k: tuple(v)
        for k, v in json.loads((out / "bn_parents.json").read_text()).items()
    }
    cpts, cells = original_bn.cpt_jeffreys(matrix, parents)
    mass = []
    for row in cells.itertuples():
        if not parents[row.factor_id]:
            continue
        ev = {
            k: int(v)
            for k, v in (part.split("=") for part in row.parent_values.split(" | "))
        }
        mass.append(
            dict(
                factor_id=row.factor_id,
                parent_values=row.parent_values,
                n=row.n,
                n_present=row.n_present,
                parent_configuration_probability=exact_query(names, parents, cpts, ev),
            )
        )
    pd.DataFrame(mass).to_csv(out / "bn_parent_cell_mass.csv", index=False)
    rows = []
    for ids in scenarios:
        probs = []
        for value in [0.1, 0.5, 0.9]:
            cc = dict(cpts)
            for row in cells[cells.n == 0].itertuples():
                vals = (
                    tuple(
                        int(part.split("=")[1])
                        for part in row.parent_values.split(" | ")
                    )
                    if row.parent_values
                    else ()
                )
                cc[(row.factor_id, vals)] = value
            probs.append(exact_query(names, parents, cc, ids))
        rows.append(
            dict(
                ids=json.dumps(ids),
                p_empty01=probs[0],
                p_empty05=probs[1],
                p_empty09=probs[2],
                range=max(probs) - min(probs),
            )
        )
    pd.DataFrame(rows).to_csv(out / "bn_empty_cell_sensitivity.csv", index=False)
    baskets = [tuple(map(int, np.flatnonzero(row))) for row in x]
    candidates = tdm.mine_dictionary(baskets, roles, 4, 20)
    published = {tuple(sorted(ids)) for ids in themes}
    rows = []
    for t in candidates:
        if len(t.items) == 1:
            continue
        ids = tuple(names[j] for j in t.items)
        p = t.support / len(x)
        ind = float(np.prod(x[:, list(t.items)].mean(0)))
        rows.append(
            dict(
                ids=json.dumps(ids),
                labels=" + ".join(dictionary.loc[list(ids), "llm_label"]),
                size=len(ids),
                support=t.support,
                lift=p / ind,
                tdm_selected=tuple(sorted(ids)) in published,
            )
        )
    frame = pd.DataFrame(rows)
    frame["support_rank"] = frame.support.rank(method="min", ascending=False).astype(
        int
    )
    frame["lift_rank"] = frame.lift.rank(method="min", ascending=False).astype(int)
    frame.to_csv(out / "common_candidates_baselines.csv", index=False)
    selected = [
        set(tuple(json.loads(s)) for s in frame[frame.tdm_selected].ids),
        set(
            tuple(json.loads(s))
            for s in frame.sort_values(["support", "ids"], ascending=[False, True])
            .head(len(themes))
            .ids
        ),
        set(
            tuple(json.loads(s))
            for s in frame.sort_values(
                ["lift", "support", "ids"], ascending=[False, False, True]
            )
            .head(len(themes))
            .ids
        ),
    ]
    indices = {v: i for i, v in enumerate(names)}
    coverage = []
    for method, items in zip(["TDM", "support", "lift"], selected):
        covered = np.zeros(len(x), dtype=bool)
        for ids in items:
            covered |= x[:, [indices[v] for v in ids]].all(axis=1)
        coverage.append(
            dict(
                method=method,
                list_size=len(items),
                overlap_with_TDM=len(items & selected[0]),
                reports_covered=int(covered.sum()),
                coverage=float(covered.mean()),
            )
        )
    pd.DataFrame(coverage).to_csv(out / "baseline_equal_budget.csv", index=False)
    return coverage


def main():
    parser = argparse.ArgumentParser(
        description="Checks on an accident-component matrix."
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--sets", type=Path, default=Path("settings/published_sets.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["bn", "tdm", "extra", "all"], default="all")
    args = parser.parse_args()

    matrix, dictionary = read_data(args.source)
    selection = json.loads(args.sets.read_text(encoding="utf-8"))
    scenarios, themes = selection["scenarios"], selection["themes"]
    if not scenarios or not themes:
        parser.error("Provide at least one scenario and one multi-component theme.")
    missing = {item for group in scenarios + themes for item in group} - set(
        matrix.columns
    )
    if missing:
        parser.error(f"Components absent from the matrix: {sorted(missing)}")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode in {"bn", "all"}:
        run_bn(matrix, dictionary, scenarios, args.output)
    if args.mode in {"tdm", "all"}:
        run_tdm(matrix, themes, args.output)
    if args.mode in {"extra", "all"}:
        run_extra(matrix, dictionary, scenarios, themes, args.output)


if __name__ == "__main__":
    main()
