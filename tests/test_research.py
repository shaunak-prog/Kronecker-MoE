"""Tests for post-Phase-4 research tooling (separate from locked sweep).

Covers research_sweep presets/config matching, analyze_research validation and
aggregation (including the measured-pilot TeX writer), and the slow-learning
initialization diagnostic. Locked Phase-4 logic is covered in test_sweep_lm.py.
"""

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import analyze_research  # noqa: E402
import diagnose_slow_learning  # noqa: E402
import research_sweep  # noqa: E402
import sweep_lm  # noqa: E402
import train_lm  # noqa: E402


def test_research_presets_roundtrip_through_train_lm_parser():
    for preset, spec in research_sweep.PRESETS.items():
        for cfg in spec["configs"]:
            argv = ["--ffn", cfg["ffn"], "--d-ff", str(cfg["d_ff"])] \
                + sweep_lm.backend_flags(cfg["ffn"], cfg["ffn_kwargs"]) \
                + cfg["extra"]
            parsed = train_lm.build_parser().parse_args(argv)
            assert parsed.ffn == cfg["ffn"]
            assert parsed.d_ff == cfg["d_ff"]
            assert train_lm.ffn_kwargs_from_args(parsed) == cfg["ffn_kwargs"]


def test_research_presets_accounting_goals():
    # iso_total_724 anchors on the equal-active Kron r=6 geometry (~724K total)
    st = {c["name"]: sweep_lm.model_stats(
              c["ffn"], c["d_ff"], c["ffn_kwargs"], vocab_size=3000)
          for c in research_sweep.PRESETS["iso_total_724"]["configs"]}
    target = st["kronecker_cal_r6"]["total_params"]
    for name in ("dense186", "dense_moe23", "lowrank_r6"):
        assert abs(st[name]["total_params"] - target) / target < 0.01
    # exact FFN storage match between Kronecker r6 and low-rank r6
    assert st["lowrank_r6"]["ffn_params"] == st["kronecker_cal_r6"]["ffn_params"]
    assert st["lowrank_r6"]["total_params"] == st["kronecker_cal_r6"]["total_params"]

    # architecture variants stay at the same ~724K total storage point
    arch = {c["name"]: sweep_lm.model_stats(
                c["ffn"], c["d_ff"], c["ffn_kwargs"], vocab_size=3000)
            for c in research_sweep.PRESETS["architecture"]["configs"]}
    target = arch["kron_cal_r6"]["total_params"]
    for name, stats in arch.items():
        assert abs(stats["total_params"] - target) / target < 0.001, name
    # 3 output-scale scalars per block x 2 blocks.
    assert arch["scale_r6"]["total_params"] == target + 6
    assert arch["hybrid_r5_d30"]["total_params"] == target
    assert arch["res_r4_res2"]["total_params"] == target
    assert arch["hybrid_r5_d30"]["active_macs_per_token_layer"] < \
        arch["kron_cal_r6"]["active_macs_per_token_layer"]
    assert arch["res_r4_res2"]["active_macs_per_token_layer"] < \
        arch["hybrid_r5_d30"]["active_macs_per_token_layer"]


def test_research_run_path_and_dry(capsys):
    args = research_sweep.build_parser().parse_args(
        ["--preset", "iso_total_724", "--out-dir", "tmp_out"])
    cfg = research_sweep.PRESETS["iso_total_724"]["configs"][0]
    assert research_sweep.run_tag("iso_total_724", "dense186", 1) == \
        "iso_total_724_dense186_s1"
    assert research_sweep.run_path(args, cfg, 1) == os.path.join(
        "tmp_out", "lm_dense_tinystories_iso_total_724_dense186_s1.json")
    assert research_sweep.summary_path(args) == os.path.join(
        "tmp_out", "sweep_research_iso_total_724.json")
    research_sweep._dry(args)
    out = capsys.readouterr().out
    assert "dense186" in out and "724,096" in out


def _make_result(preset, cfg, seed, steps=200, ppl=30.0, extra_override=None):
    ns = research_sweep.build_parser().parse_args(
        ["--preset", preset, "--steps", str(steps)])
    ex = research_sweep._expected_extra(ns, cfg) if extra_override is None \
        else extra_override
    st = sweep_lm.model_stats(cfg["ffn"], cfg["d_ff"], cfg["ffn_kwargs"],
                              vocab_size=ns.vocab)
    curve = [
        {"step": 0, "train_ce": 8.0, "val_ce": 8.0, "val_ppl": 3000.0,
         "telemetry": {}},
        {"step": steps - 1, "train_ce": 3.4, "val_ce": 3.4,
         "val_ppl": ppl, "telemetry": {}},
    ]
    return {
        "protocol": train_lm.PROTOCOL,
        "ffn": cfg["ffn"],
        "data": ns.data,
        "total_params": st["total_params"],
        "ffn_params": st["ffn_params"],
        "steps": steps,
        "secs": 10.0,
        "curve": curve,
        "final_val_ce": 3.4,
        "final_val_ppl": ppl,
        "seed": seed,
        "device": "cpu",
        "config": {
            "d_model": sweep_lm.BASE_MODEL["d_model"],
            "d_ff": cfg["d_ff"],
            "layers": sweep_lm.BASE_MODEL["n_layers"],
            "heads": sweep_lm.BASE_MODEL["n_heads"],
            "batch": ns.batch,
            "seq": ns.seq,
            "lr": ns.lr,
            "eval_every": ns.eval_every,
            "weight_decay": ex["weight_decay"],
            "bank_lr_mult": ex["bank_lr_mult"],
            "bank_wd": ex["bank_wd"],
            "warmup_frac": ex["warmup_frac"],
            "vocab_cap": ns.vocab,
            "ffn_kwargs": cfg["ffn_kwargs"],
        },
    }


def test_research_matches_accepts_valid_and_rejects_stale():
    args = research_sweep.build_parser().parse_args(
        ["--preset", "iso_total_724", "--steps", "200"])
    cfg = research_sweep.PRESETS["iso_total_724"]["configs"][0]
    res = _make_result("iso_total_724", cfg, 0, steps=200)
    assert research_sweep._matches(res, args, cfg, 0)
    # stale protocol
    bad = json.loads(json.dumps(res))
    bad["protocol"] = 1
    assert not research_sweep._matches(bad, args, cfg, 0)
    # wrong seed
    assert not research_sweep._matches(res, args, cfg, 1)
    # wrong ffn kwargs
    bad = json.loads(json.dumps(res))
    bad["config"]["ffn_kwargs"]["rank"] = 99
    assert not research_sweep._matches(bad, args, cfg, 0)


def test_analyze_research_validates_and_writes_tex(tmp_path):
    results = tmp_path / "research"
    results.mkdir()
    cfgs = {c["name"]: c
            for c in research_sweep.PRESETS["iso_total_724"]["configs"]}
    ns = research_sweep.build_parser().parse_args(
        ["--preset", "iso_total_724", "--steps", "200",
         "--out-dir", str(results)])
    # one seed: anchor ppl 28, dense186 27, lowrank 29
    values = {"kronecker_cal_r6": 28.0, "dense186": 27.0, "lowrank_r6": 29.0}
    for name, ppl in values.items():
        res = _make_result("iso_total_724", cfgs[name], 0, steps=200, ppl=ppl)
        path = research_sweep.run_path(ns, cfgs[name], 0)
        with open(path, "w") as f:
            json.dump(res, f)
    analysis = analyze_research.analyze_research(
        str(results), locked_dir=str(tmp_path / "no_locked"))
    assert analysis["validation"]["checked_files"] == 3
    assert analysis["validation"]["all_passed"], analysis["validation"]["errors"]
    cells = analysis["presets"]["iso_total_724"]["200"]["cells"]
    assert cells["kronecker_cal_r6"]["final_val_ppl"]["mean"] == pytest.approx(28.0)
    assert cells["kronecker_cal_r6"]["final_val_ppl"]["std"] is None
    d = cells["dense186"]["delta_ppl_vs_anchor"]
    assert d["mean"] == pytest.approx(-1.0)
    assert d["wins"] == 1 and d["n"] == 1
    # CSV + report + TeX writer run on the partial fixture
    out = tmp_path / "analysis"
    out.mkdir()
    analyze_research.write_csvs(analysis, str(out))
    analyze_research.write_report(analysis, str(out))
    assert (out / "summary_table.csv").exists()
    assert (out / "REPORT.md").exists()
    analysis["_locked_dir"] = None
    tex = tmp_path / "pilot_results.tex"
    analyze_research.write_tex(analysis, str(tex),
                               fig_dir=str(tmp_path / "no_figs"))
    body = tex.read_text()
    assert "27.00" in body and "28.00" in body
    assert "tabular" in body and "research_pilot.png" not in body


def test_analyze_research_architecture_preset_and_figure(tmp_path):
    results = tmp_path / "research"
    results.mkdir()
    cfgs = {c["name"]: c
            for c in research_sweep.PRESETS["architecture"]["configs"]}
    ns = research_sweep.build_parser().parse_args(
        ["--preset", "architecture", "--steps", "200",
         "--out-dir", str(results)])
    values = {
        "kron_cal_r6": 30.0, "monarch_r6": 29.0, "scale_r6": 30.5,
        "hybrid_r5_d30": 28.5, "res_r4_res2": 31.0,
    }
    for name, ppl in values.items():
        res = _make_result("architecture", cfgs[name], 0, steps=200,
                           ppl=ppl)
        with open(research_sweep.run_path(ns, cfgs[name], 0), "w") as f:
            json.dump(res, f)
    analysis = analyze_research.analyze_research(
        str(results), locked_dir=str(tmp_path / "no_locked"))
    assert analysis["validation"]["checked_files"] == 5
    assert analysis["validation"]["all_passed"], analysis["validation"]["errors"]
    cells = analysis["presets"]["architecture"]["200"]["cells"]
    assert set(cells) == set(values)
    assert cells["hybrid_r5_d30"]["delta_ppl_vs_anchor"]["mean"] == \
        pytest.approx(-1.5)
    assert cells["res_r4_res2"]["delta_ppl_vs_anchor"]["wins"] == 0
    out = tmp_path / "analysis"
    out.mkdir()
    analyze_research.write_csvs(analysis, str(out))
    analyze_research.write_report(analysis, str(out))
    report = (out / "REPORT.md").read_text()
    assert "architecture" in report
    for name in values:
        assert name in report
    figs = analyze_research.make_figures(analysis, str(out))
    assert any(p.endswith("research_architecture.png") for p in figs)
    assert any(p.endswith("research_architecture.svg") for p in figs)


def test_analyze_research_rejects_dead_experts_and_bad_curve(tmp_path):
    results = tmp_path / "research"
    results.mkdir()
    cfg = research_sweep.PRESETS["iso_total_724"]["configs"][0]
    ns = research_sweep.build_parser().parse_args(
        ["--preset", "iso_total_724", "--steps", "200",
         "--out-dir", str(results)])
    bad_dead = _make_result("iso_total_724", cfg, 0, steps=200)
    bad_dead["curve"][-1]["telemetry"] = {"block0_aux_loss": 0.01,
                                          "block0_dead_experts": 1}
    with open(research_sweep.run_path(ns, cfg, 0), "w") as f:
        json.dump(bad_dead, f)
    bad_curve = _make_result("iso_total_724", cfg, 1, steps=200)
    bad_curve["curve"] = bad_curve["curve"][:1]
    with open(research_sweep.run_path(ns, cfg, 1), "w") as f:
        json.dump(bad_curve, f)
    analysis = analyze_research.analyze_research(
        str(results), locked_dir=str(tmp_path / "no_locked"))
    errs = analysis["validation"]["errors"]
    assert len(errs) == 2
    assert any("dead experts" in e for e in errs)
    assert any("eval points" in e for e in errs)


def test_slow_learning_diagnostic_separates_asymmetric_and_calibrated_init():
    base = dict(n_experts=8, r_shared=1, top_k=2, jitter=0.1)
    asym, _ = diagnose_slow_learning.run_init_and_grad(
        "kronecker_r2", "kronecker", 352, dict(base, rank=2))
    cal, _ = diagnose_slow_learning.run_init_and_grad(
        "kronecker_cal_r2", "kronecker-cal", 352, dict(base, rank=2))
    assert asym["init"]["ratio_mean"] < 0.05
    assert 0.5 < cal["init"]["ratio_mean"] < 1.5
    assert cal["grad_groups_l2"]["bank_B"] > 100 * asym["grad_groups_l2"]["bank_B"]
    assert cal["total_params"] == asym["total_params"]
