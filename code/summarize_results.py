"""Recalculate manuscript statistics and verify matched comparisons."""

import argparse
from collections import defaultdict
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent.parent
METHODS = ("confidence", "angle", "margin")


def records(folder, name):
    with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_equal_budget(table, identifier):
    groups = defaultdict(dict)
    for row in table:
        group = tuple(row[key] for key in identifier)
        assert row["method"] not in groups[group], f"Duplicate comparison {group}"
        groups[group][row["method"]] = row
    for group, methods in groups.items():
        assert tuple(methods) == METHODS, (group, methods)
        for key in ("eligible", "selected", "anchors", "common", "truth_targets"):
            if key in next(iter(methods.values())):
                assert len({row[key] for row in methods.values()}) == 1, (group, key)


def aggregate_risk(rows, fixed, stratum):
    results = {}
    for method in METHODS:
        selected = [r for r in rows if float(r["retention"]) == fixed and r["stratum"] == stratum and r["method"] == method]
        n = sum(int(r["selected"]) for r in selected)
        if not n:
            continue
        bad = sum(int(r["wrong"]) for r in selected)
        results[method] = dict(
            n=n, wrong=bad, wrong_pct=100.0 * bad / n,
            mae_mm=math.fsum(int(r["selected"]) * float(r["mae_mm"]) for r in selected) / n,
        )
    return results


def aggregate_propagation(rows):
    output = {}
    for method in METHODS:
        values = [r for r in rows if r["method"] == method]
        common = sum(int(r["common"]) for r in values)
        denom = sum(int(r["truth_targets"]) for r in values)
        if not denom:
            continue
        output[method] = dict(
            common=common,
            coverage_pct=100 * sum(int(r["covered"]) for r in values) / denom,
            common_mae_mm=math.fsum(
                int(r["common"]) * float(r["common_mae_mm"] or 0) for r in values
            ) / common if common else None,
        )
    return output


def dtu(folder):
    rr, pp, nn = (records(folder, f) for f in ("risk", "propagation", "candidate_pools"))
    check_equal_budget(rr, ("scan", "split", "reference", "source", "stratum", "retention"))
    check_equal_budget(pp, ("scan", "split", "reference", "source"))
    totals = {key: sum(int(row[key]) for row in nn) for key in ("original", "scored", "truth_valid", "subpixel", "margin_gt_002")}
    tables = {}
    for scan, split in sorted({(r["scan"], r["split"]) for r in nn}):
        key = f"scan{scan}_{split}"
        risk = [r for r in rr if (r["scan"], r["split"]) == (scan, split)]
        propagation = [r for r in pp if (r["scan"], r["split"]) == (scan, split)]
        pools = [r for r in nn if (r["scan"], r["split"]) == (scan, split)]
        shifts = [float(r["median_gt_shift_px"]) for r in pools if r["median_gt_shift_px"]]
        tables[key] = dict(
            n_valid=sum(int(x["truth_valid"]) for x in pools),
            n_subpixel=sum(int(x["subpixel"]) for x in pools),
            pair_median_range_px=[min(shifts), max(shifts)] if shifts else None,
            risk_at_70=aggregate_risk(risk, .70, "all"),
            risk_subpixel_at_70=aggregate_risk(risk, .70, "subpixel"),
            propagation=aggregate_propagation(propagation),
        )
    return dict(totals=totals, tables=tables)


def controlled(folder):
    risk, pools = (records(folder, name) for name in ("risk", "candidate_pools"))
    check_equal_budget(risk, ("texture", "baseline_m", "seed", "reference", "source", "stratum", "retention"))
    output = {}
    for baseline in sorted({float(r["baseline_m"]) for r in pools}):
        rows = [r for r in pools if float(r["baseline_m"]) == baseline]
        n = sum(int(r["scored"]) for r in rows)
        passed = sum(int(r["absolute_gate"]) for r in rows)
        original = sum(int(r["original"]) for r in rows)
        m = median(float(r["median_shift_px"]) for r in rows)
        output[baseline] = dict(
            n_seeds=len({r["seed"] for r in rows}),
            median_pair_shift_px=m, candidate_count=n, gate_passed=passed, gate_pass_pct=100 * passed / n,
            original_wrong_pct=100 * sum(int(r["wrong_original"]) for r in rows) / original,
            risk_at_70=aggregate_risk([r for r in risk if float(r["baseline_m"]) == baseline], .70, "all"),
            per_texture={
                texture: aggregate_risk([r for r in risk if float(r["baseline_m"]) == baseline and r["texture"] == texture], .70, "all")
                for texture in ("aperiodic", "periodic", "weak")
            },
        )
    assert output[0.0]["gate_passed"] == 0
    return output


def mesh_table(parent):
    output = {}
    for file in sorted(parent.glob("**/results.json")):
        data = json.loads(file.read_text(encoding="utf-8"))
        assert all(math.isfinite(data[key]) for key in ("mean_d2s", "mean_s2d", "overall"))
        assert math.isclose(data["overall"], (data["mean_d2s"] + data["mean_s2d"]) / 2)
        case_file = file.with_name("case.json")
        meta = json.loads(case_file.read_text(encoding="utf-8")) if case_file.is_file() else {}
        output[file.parent.relative_to(parent).as_posix()] = dict(metrics=data, **meta)
    return output


def distance_audit(parent, cases):
    audit = {}
    for case in cases:
        file = parent / case / "distance_counts.json"
        if not file.is_file():
            continue
        data = json.loads(file.read_text(encoding="utf-8"))
        if data["threshold_mm"] != 20:
            raise ValueError(f"Expected a 20 mm cutoff in {file}")
        audit[case] = {}
        for direction in ("d2s", "s2d"):
            compared = data[direction]["compared"]
            excluded = data[direction]["excluded"]
            if not 0 <= excluded < compared:
                raise ValueError(f"Invalid distance counts for {direction} in {file}")
            audit[case][direction] = dict(
                compared=compared, excluded_at_20mm=excluded,
                excluded_pct=100 * excluded / compared,
            )
    if audit and audit.keys() != cases.keys():
        raise ValueError("All evaluated TSDF cases must have distance counts")
    return audit


def hashes():
    output = {}
    paths = itertools.chain(
        (ROOT / "data").glob("*_overlap/scan*/dense/fused.ply"),
        (ROOT / "data").glob("*_overlap/scan*/images/*.png"),
        (ROOT / "data").glob("*_overlap/scan*/normals_metric3d/*.npy"),
        (ROOT / "data").glob("*_overlap/scan*/sparse/0/*.bin"),
        (ROOT / "data").glob("*_overlap/scan*/cameras.npz"),
        (ROOT / "data").glob("Points/stl/*.ply"),
        (ROOT / "data").glob("ObsMask/*.mat"),
    )
    for path in sorted(paths):
        checksum = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                checksum.update(block)
        output[path.relative_to(ROOT).as_posix()] = dict(bytes=path.stat().st_size, sha256=checksum.hexdigest())
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    results = parser.parse_args().results
    mesh_dir = results / "frozen_tsdf"
    output = dict(
        dtu_official_resolution=dtu(results / "frozen_colmap"),
        dtu_subpixel_resolution=dtu(results / "frozen_colmap_low_shift"),
        controlled=controlled(results / "controlled_baseline"),
        frozen_tsdf=mesh_table(mesh_dir),
        dpgs_training=mesh_table(results / "dpgs_training"),
    )
    snap = results / "frozen_snapshot"
    if (snap / "risk.csv").exists():
        output["dpgs_snapshot"] = dtu(snap)
    audit = distance_audit(mesh_dir, output["frozen_tsdf"])
    (results / "summary.json").write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    (results / "input_manifest.json").write_text(json.dumps(hashes(), indent=2), encoding="utf-8")
    if audit:
        (results / "evaluation_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("Matched anchor counts, zero-baseline gate and available mesh metrics verified.")


if __name__ == "__main__":
    main()
