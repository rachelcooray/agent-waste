import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentwaste.features import label_waste, trajectory_features
from agentwaste.parse import action_of, parse_trajectory, split_thought_command
from agentwaste.pipeline import analyse, build_runs, synthetic_rows


def _traj(cmds_obs):
    t = [{"role": "system", "system_prompt": "sys"}]
    for c, o in cmds_obs:
        t += [{"role": "ai", "text": f"thinking\n```\n{c}\n```"}, {"role": "user", "text": o}]
    return t


def test_parse():
    thought, cmd = split_thought_command("I will look.\n```\nopen src/a.py\n```")
    assert thought == "I will look." and cmd == "open src/a.py"
    assert action_of("edit 1:4\nfoo\nend_of_edit") == "edit"
    assert action_of("") == "none"
    sys_, steps = parse_trajectory(_traj([("ls", "a b"), ("open a", "...")]))
    assert sys_ == "sys" and [s.action for s in steps] == ["ls", "open"]
    assert steps[0].obs_tokens > 0


def test_parse_json_string():
    import json
    _, steps = parse_trajectory(json.dumps(_traj([("ls", "x")])))
    assert len(steps) == 1


def test_waste_labels():
    _, steps = parse_trajectory(_traj([
        ("python r.py", "Traceback (most recent call last):\nNameError"),
        ("python r.py", "Traceback (most recent call last):\nNameError"),
        ("scroll_down", "."), ("scroll_down", "."), ("scroll_down", "."), ("scroll_down", "."),
        ("edit 1:2\nx\nend_of_edit", "Your proposed edit has introduced new syntax error(s)."),
        ("thinking without a command", "."),
    ]))
    steps[-1].command, steps[-1].action = "", "none"
    label_waste(steps)
    assert "error" in steps[0].flags
    assert {"repeat", "retry_error"} <= steps[1].flags
    assert "scroll_spam" not in steps[4].flags and "scroll_spam" in steps[5].flags
    assert "broken_edit" in steps[6].flags
    assert "no_command" in steps[7].flags
    f = trajectory_features(steps, upto=3)
    assert f["n_steps"] == 3 and 0 < f["waste_share"] < 1


def test_rerun_after_edit_is_not_waste():
    _, steps = parse_trajectory(_traj([
        ("python r.py", "Traceback (most recent call last):\nNameError"),
        ("edit 3:3\nx = 1\nend_of_edit", "File updated."),
        ("python r.py", "ok"),
        ("python r.py", "ok"),
    ]))
    label_waste(steps)
    assert "repeat" not in steps[2].flags
    assert "repeat" in steps[3].flags


def test_cycle():
    _, steps = parse_trajectory(_traj([("open a", "."), ("python x", "."),
                                       ("open b", "."), ("python y", "."),
                                       ("open c", "."), ("python z", "."),
                                       ("open d", "."), ("python w", ".")]))
    label_waste(steps)
    assert any("cycle" in s.flags for s in steps)


def test_end_to_end(tmp_path):
    runs = build_runs(synthetic_rows(240))
    s = analyse(runs, tmp_path)
    assert (tmp_path / "dashboard.html").stat().st_size > 10_000
    import pandas as pd
    det = pd.read_csv(tmp_path / "early_detection.csv")
    assert len(det) >= 3
    assert det.auc_gbm.max() > 0.7  # synthetic failures are loopier, so detectable
    per = pd.read_csv(tmp_path / "per_run.csv")
    assert per[per.resolved == 0].n_steps.mean() > per[per.resolved == 1].n_steps.mean()
    assert s["n_runs"] == 240


def test_stats_outputs(tmp_path):
    import json
    import pandas as pd
    analyse(build_runs(synthetic_rows(240)), tmp_path)
    det = pd.read_csv(tmp_path / "early_detection.csv")
    assert {"auc_tokens_only", "auc_best_lo", "auc_best_hi"} <= set(det.columns)
    assert (det.auc_best_lo <= det[["auc_logreg", "auc_gbm"]].max(axis=1)).all()
    curve = pd.read_csv(tmp_path / "tradeoff_curve.csv")
    assert len(curve) and curve.groupby("k").tokens_saved_share.apply(lambda v: v.is_monotonic_increasing).all()
    h1 = json.loads((tmp_path / "stats_h1.json").read_text())
    assert h1["median_waste_failed"] > h1["median_waste_resolved"] and h1["mannwhitney_p"] < 0.05
