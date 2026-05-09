"""Server workflow script checks."""
from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import importlib.util


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_NAMES = [
    "server_env.sh",
    "server_smoke.sh",
    "server_run_task.sh",
    "server_combine_by_method.sh",
    "slurm_method_common.sh",
    "slurm_baseline.sh",
    "slurm_residual_onestep.sh",
    "slurm_gms_rfc.sh",
    "slurm_esn_10.sh",
    "slurm_esn_50.sh",
    "slurm_esn_100.sh",
    "slurm_long_range_xy.sh",
    "slurm_long_xy_alpha_sweep.sh",
    "slurm_real_series_study.sh",
    "slurm_shot_sweep.sh",
    "run_real_series_study.sh",
]


class ServerScriptTest(unittest.TestCase):
    def test_server_scripts_exist_and_parse(self) -> None:
        for name in SCRIPT_NAMES:
            path = ROOT / "scripts" / name
            with self.subTest(script=name):
                self.assertTrue(path.exists(), f"missing {path}")
                subprocess.run(["bash", "-n", str(path)], check=True)

    def test_server_task_script_knows_paper_tasks(self) -> None:
        text = (ROOT / "scripts" / "server_run_task.sh").read_text(encoding="utf-8")
        for task in [
            "synthetic_nmts_easy",
            "synthetic_nmts_medium",
            "synthetic_nmts_hard",
            "ising_dt030",
            "ising_dt080",
            "ecg200",
            "ecg200_beatcurve",
            "etth1",
            "long_range_xy",
            "long_xy_sr_dt030",
            "long_xy_sr_dt060",
            "long_xy_sr_dt030_s50",
            "long_xy_sr_dt060_s50",
            "long_xy_lr_dt030",
            "long_xy_lr_dt060",
        ]:
            with self.subTest(task=task):
                self.assertIn(task, text)

    def test_combine_script_includes_large_esn_baselines_by_default(self) -> None:
        text = (ROOT / "scripts" / "server_combine_by_method.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("baseline,residual_onestep,gms_rfc,esn_10,esn_50,esn_100", text)

    def test_default_main_tasks_use_ecg200_beatcurve_instead_of_power_demand(self) -> None:
        text = (ROOT / "scripts" / "server_env.sh").read_text(encoding="utf-8")
        default_line = next(line for line in text.splitlines() if line.startswith("TASKS="))
        self.assertIn("ecg200_beatcurve", default_line)
        self.assertNotIn(" ecg200 ", f" {default_line} ")
        self.assertNotIn("power_demand ", default_line)
        self.assertNotIn("power_demand_daycurve", default_line)

    def test_method_slurm_arrays_match_seven_default_tasks(self) -> None:
        for name in [
            "slurm_baseline.sh",
            "slurm_residual_onestep.sh",
            "slurm_gms_rfc.sh",
            "slurm_esn_10.sh",
            "slurm_esn_50.sh",
            "slurm_esn_100.sh",
        ]:
            text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
            with self.subTest(script=name):
                self.assertIn("#SBATCH --array=0-6%7", text)

class ServerCliTest(unittest.TestCase):
    def test_run_main_comparison_accepts_server_cache_dirs(self) -> None:
        script_path = ROOT / "scripts" / "run_main_comparison.py"
        spec = importlib.util.spec_from_file_location(
            "run_main_comparison", script_path
        )
        self.assertIsNotNone(spec)
        assert spec is not None and spec.loader is not None
        run_main_comparison = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run_main_comparison)

        argv = [
            "run_main_comparison.py",
            "--datasets",
            "power_demand",
            "--power-demand-cache-dir",
            "/server/cache/power",
            "--etth1-cache-dir",
            "/server/cache/etth1",
            "--output-dir",
            "/tmp/out",
        ]
        with patch("sys.argv", argv):
            args = run_main_comparison._parse_args()

        self.assertEqual(args.power_demand_cache_dir, "/server/cache/power")
        self.assertEqual(args.etth1_cache_dir, "/server/cache/etth1")

    def test_run_main_comparison_accepts_n_qubits(self) -> None:
        script_path = ROOT / "scripts" / "run_main_comparison.py"
        spec = importlib.util.spec_from_file_location(
            "run_main_comparison", script_path
        )
        self.assertIsNotNone(spec)
        assert spec is not None and spec.loader is not None
        run_main_comparison = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run_main_comparison)

        argv = [
            "run_main_comparison.py",
            "--datasets",
            "ising_nonintegrable",
            "--n-qubits",
            "6",
            "--output-dir",
            "/tmp/out",
        ]
        with patch("sys.argv", argv):
            args = run_main_comparison._parse_args()

        self.assertEqual(args.n_qubits, 6)

    def test_single_experiment_accepts_n_qubits(self) -> None:
        script_path = ROOT / "scripts" / "run_single_experiment.py"
        spec = importlib.util.spec_from_file_location(
            "run_single_experiment", script_path
        )
        self.assertIsNotNone(spec)
        assert spec is not None and spec.loader is not None
        run_single_experiment = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run_single_experiment)

        argv = [
            "run_single_experiment.py",
            "--dataset",
            "synthetic_nmts_hard",
            "--method",
            "baseline",
            "--n-qubits",
            "4",
        ]
        with patch("sys.argv", argv):
            args = run_single_experiment._parse_args()

        self.assertEqual(args.n_qubits, 4)

    def test_run_main_comparison_accepts_validation_interval(self) -> None:
        script_path = ROOT / "scripts" / "run_main_comparison.py"
        spec = importlib.util.spec_from_file_location(
            "run_main_comparison", script_path
        )
        self.assertIsNotNone(spec)
        assert spec is not None and spec.loader is not None
        run_main_comparison = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run_main_comparison)

        argv = [
            "run_main_comparison.py",
            "--datasets",
            "synthetic_nmts_hard",
            "--validation-interval",
            "5",
            "--output-dir",
            "/tmp/out",
        ]
        with patch("sys.argv", argv):
            args = run_main_comparison._parse_args()

        self.assertEqual(args.validation_interval, 5)

    def test_run_main_comparison_accepts_patience(self) -> None:
        script_path = ROOT / "scripts" / "run_main_comparison.py"
        spec = importlib.util.spec_from_file_location(
            "run_main_comparison", script_path
        )
        self.assertIsNotNone(spec)
        assert spec is not None and spec.loader is not None
        run_main_comparison = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run_main_comparison)

        argv = [
            "run_main_comparison.py",
            "--datasets",
            "synthetic_nmts_hard",
            "--patience",
            "4",
            "--output-dir",
            "/tmp/out",
        ]
        with patch("sys.argv", argv):
            args = run_main_comparison._parse_args()

        self.assertEqual(args.patience, 4)

    def test_single_experiment_accepts_patience(self) -> None:
        script_path = ROOT / "scripts" / "run_single_experiment.py"
        spec = importlib.util.spec_from_file_location(
            "run_single_experiment", script_path
        )
        self.assertIsNotNone(spec)
        assert spec is not None and spec.loader is not None
        run_single_experiment = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run_single_experiment)

        argv = [
            "run_single_experiment.py",
            "--dataset",
            "synthetic_nmts_hard",
            "--method",
            "gms_rfc",
            "--patience",
            "4",
        ]
        with patch("sys.argv", argv):
            args = run_single_experiment._parse_args()

        self.assertEqual(args.patience, 4)

    def test_main_and_single_experiment_accept_measurement_mitigation_controls(self) -> None:
        main_path = ROOT / "scripts" / "run_main_comparison.py"
        main_spec = importlib.util.spec_from_file_location(
            "run_main_comparison_measurement_controls", main_path
        )
        self.assertIsNotNone(main_spec)
        assert main_spec is not None and main_spec.loader is not None
        run_main_comparison = importlib.util.module_from_spec(main_spec)
        main_spec.loader.exec_module(run_main_comparison)

        single_path = ROOT / "scripts" / "run_single_experiment.py"
        single_spec = importlib.util.spec_from_file_location(
            "run_single_experiment_measurement_controls", single_path
        )
        self.assertIsNotNone(single_spec)
        assert single_spec is not None and single_spec.loader is not None
        run_single_experiment = importlib.util.module_from_spec(single_spec)
        single_spec.loader.exec_module(run_single_experiment)

        main_argv = [
            "run_main_comparison.py",
            "--datasets",
            "ising_nonintegrable",
            "--readout-ridge-beta",
            "1e-4",
            "--feedback-ema-alpha",
            "0.1",
            "--feedback-filter",
            "observer",
            "--feedback-filter-process-var",
            "1e-3",
            "--feedback-filter-deadband-c",
            "2.0",
            "--readout-denoise",
            "pca",
            "--readout-ema-alpha",
            "0.3",
            "--readout-pca-components",
            "4",
            "--qrc-shot-split-groups",
            "4",
            "--output-dir",
            "/tmp/out",
        ]
        with patch("sys.argv", main_argv):
            main_args = run_main_comparison._parse_args()

        single_argv = [
            "run_single_experiment.py",
            "--dataset",
            "ising_nonintegrable",
            "--method",
            "gms_rfc",
            "--readout-ridge-beta",
            "1e-4",
            "--feedback-ema-alpha",
            "0.1",
            "--feedback-filter",
            "deadband",
            "--feedback-filter-process-var",
            "1e-3",
            "--feedback-filter-deadband-c",
            "2.0",
            "--readout-denoise",
            "ema",
            "--readout-ema-alpha",
            "0.2",
            "--readout-pca-components",
            "3",
            "--qrc-shot-split-groups",
            "2",
        ]
        with patch("sys.argv", single_argv):
            single_args = run_single_experiment._parse_args()

        self.assertEqual(main_args.readout_ridge_beta, 1e-4)
        self.assertEqual(main_args.feedback_ema_alpha, 0.1)
        self.assertEqual(main_args.feedback_filter, "observer")
        self.assertEqual(main_args.feedback_filter_process_var, 1e-3)
        self.assertEqual(main_args.feedback_filter_deadband_c, 2.0)
        self.assertEqual(main_args.readout_denoise, "pca")
        self.assertEqual(main_args.readout_ema_alpha, 0.3)
        self.assertEqual(main_args.readout_pca_components, 4)
        self.assertEqual(main_args.qrc_shot_split_groups, 4)
        self.assertEqual(single_args.readout_ridge_beta, 1e-4)
        self.assertEqual(single_args.feedback_ema_alpha, 0.1)
        self.assertEqual(single_args.feedback_filter, "deadband")
        self.assertEqual(single_args.feedback_filter_process_var, 1e-3)
        self.assertEqual(single_args.feedback_filter_deadband_c, 2.0)
        self.assertEqual(single_args.readout_denoise, "ema")
        self.assertEqual(single_args.readout_ema_alpha, 0.2)
        self.assertEqual(single_args.readout_pca_components, 3)
        self.assertEqual(single_args.qrc_shot_split_groups, 2)

    def test_server_scripts_expose_feedback_speed_controls(self) -> None:
        server_env = (ROOT / "scripts" / "server_env.sh").read_text(
            encoding="utf-8"
        )
        server_run_task = (ROOT / "scripts" / "server_run_task.sh").read_text(
            encoding="utf-8"
        )
        long_sequence = (ROOT / "scripts" / "slurm_long_sequence_controlled.sh").read_text(
            encoding="utf-8"
        )
        n_scaling = (ROOT / "scripts" / "slurm_n_qubit_scaling.sh").read_text(
            encoding="utf-8"
        )

        self.assertIn("FEEDBACK_VALIDATION_INTERVAL", server_env)
        self.assertIn("FEEDBACK_PATIENCE", server_env)
        self.assertIn("--validation-interval", server_run_task)
        self.assertIn("--patience", server_run_task)
        self.assertIn("LONG_SEQ_VALIDATION_INTERVAL", long_sequence)
        self.assertIn("LONG_SEQ_PATIENCE", long_sequence)
        self.assertIn("N_SCALING_VALIDATION_INTERVAL", n_scaling)
        self.assertIn("N_SCALING_PATIENCE", n_scaling)

    def test_server_scripts_expose_measurement_mitigation_controls(self) -> None:
        server_env = (ROOT / "scripts" / "server_env.sh").read_text(
            encoding="utf-8"
        )
        server_run_task = (ROOT / "scripts" / "server_run_task.sh").read_text(
            encoding="utf-8"
        )
        shot_sweep = (ROOT / "scripts" / "slurm_shot_sweep.sh").read_text(
            encoding="utf-8"
        )

        self.assertIn("READOUT_RIDGE_BETA", server_env)
        self.assertIn("FEEDBACK_EMA_ALPHA", server_env)
        self.assertIn("FEEDBACK_FILTER", server_env)
        self.assertIn("FEEDBACK_FILTER_PROCESS_VAR", server_env)
        self.assertIn("FEEDBACK_FILTER_DEADBAND_C", server_env)
        self.assertIn("QRC_SHOT_SPLIT_GROUPS", server_env)
        self.assertIn("--readout-ridge-beta", server_run_task)
        self.assertIn("--feedback-ema-alpha", server_run_task)
        self.assertIn("--feedback-filter", server_run_task)
        self.assertIn("--feedback-filter-process-var", server_run_task)
        self.assertIn("--feedback-filter-deadband-c", server_run_task)
        self.assertIn("--qrc-shot-split-groups", server_run_task)
        self.assertIn("SHOT_SWEEP_READOUT_RIDGE_BETA", shot_sweep)
        self.assertIn("SHOT_SWEEP_FEEDBACK_EMA_ALPHA", shot_sweep)
        self.assertIn("SHOT_SWEEP_SPLIT_GROUPS", shot_sweep)
        self.assertIn("--readout-ridge-beta", shot_sweep)
        self.assertIn("--feedback-ema-alpha", shot_sweep)
        self.assertIn("--qrc-shot-split-groups", shot_sweep)

    def test_feedback_filter_slurm_script_exposes_filter_grid(self) -> None:
        text = (ROOT / "scripts" / "slurm_feedback_filter_noise.sh").read_text(
            encoding="utf-8"
        )
        fast_text = (ROOT / "scripts" / "slurm_feedback_filter_noise_fast.sh").read_text(
            encoding="utf-8"
        )

        self.assertIn("observer_p1e-4", text)
        self.assertIn("deadband_c2", text)
        self.assertIn("--feedback-filter", text)
        self.assertIn("--feedback-filter-process-var", text)
        self.assertIn("--feedback-filter-deadband-c", text)
        self.assertIn("--array=0-20%9", text)
        self.assertIn("#SBATCH --cpus-per-task=4", fast_text)
        self.assertIn("#SBATCH --array=0-20%21", fast_text)
        self.assertIn("JAX_PLATFORM_NAME", fast_text)
        self.assertIn("JAX_PLATFORMS", fast_text)

    def test_readout_denoising_slurm_script_exposes_svd_filter_grid(self) -> None:
        text = (ROOT / "scripts" / "slurm_readout_denoising_sweep.sh").read_text(
            encoding="utf-8"
        )

        self.assertIn("READOUT_DENOISE_VALUES", text)
        self.assertIn("none ema_a0.1 ema_a0.3 pca_k2 pca_k4 pca_k6", text)
        self.assertIn("READOUT_DENOISE_SHOTS", text)
        self.assertIn("exact 2048 131072 1048576 16777216", text)
        self.assertIn("--readout-denoise", text)
        self.assertIn("--readout-ema-alpha", text)
        self.assertIn("--readout-pca-components", text)

    def test_main_figure_script_uses_nature_style_controls(self) -> None:
        text = (ROOT / "scripts" / "make_paper_figures_v2.py").read_text(
            encoding="utf-8"
        )

        self.assertIn("NATURE_DOUBLE_COLUMN_IN", text)
        self.assertIn("NATURE_MAX_HEIGHT_IN", text)
        self.assertIn('"font.sans-serif"', text)
        self.assertIn("Arial", text)
        self.assertIn("Helvetica", text)
        self.assertIn("label = chr(ord('a') + index)", text)
        self.assertIn("fontsize=8", text)
        self.assertIn("ax.grid(False)", text)
        self.assertNotIn("fig.suptitle", text)

    def test_long_sequence_figure_uses_nature_style_controls(self) -> None:
        text = (ROOT / "scripts" / "make_long_sequence_maintext_figure.py").read_text(
            encoding="utf-8"
        )

        self.assertIn("NATURE_DOUBLE_COLUMN_IN", text)
        self.assertIn('"font.sans-serif"', text)
        self.assertIn("Arial", text)
        self.assertIn("Helvetica", text)
        self.assertIn("label = chr(ord('a') + index)", text)
        self.assertIn("fontsize=8", text)
        self.assertIn("ax.grid(False)", text)
        self.assertNotIn("fig.suptitle", text)
        self.assertNotIn('color="white"', text)

    def test_paper_figures_accept_scaling_results_root(self) -> None:
        script_path = ROOT / "scripts" / "make_paper_figures_v2.py"
        spec = importlib.util.spec_from_file_location(
            "make_paper_figures_v2", script_path
        )
        self.assertIsNotNone(spec)
        assert spec is not None and spec.loader is not None
        make_paper_figures_v2 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(make_paper_figures_v2)

        argv = [
            "make_paper_figures_v2.py",
            "--n-scaling-root",
            "/tmp/scaling",
        ]
        with patch("sys.argv", argv):
            args = make_paper_figures_v2._parse_args()

        self.assertEqual(str(args.n_scaling_root), "/tmp/scaling")

    def test_run_main_comparison_knows_named_synthetic_presets(self) -> None:
        text = (ROOT / "scripts" / "run_main_comparison.py").read_text(
            encoding="utf-8"
        )
        for dataset in (
            "synthetic_nmts_easy",
            "synthetic_nmts_medium",
            "synthetic_nmts_hard",
        ):
            with self.subTest(dataset=dataset):
                self.assertIn(dataset, text)

    def test_run_main_comparison_knows_long_range_xy_options(self) -> None:
        text = (ROOT / "scripts" / "run_main_comparison.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("long_range_xy", text)
        self.assertIn("long_xy_lr_dt060", text)
        self.assertIn("--long-xy-alpha", text)

    def test_run_main_comparison_knows_ecg200_options(self) -> None:
        text = (ROOT / "scripts" / "run_main_comparison.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("ecg200", text)
        self.assertIn("ecg200_beatcurve", text)
        self.assertIn("--ecg200-cache-dir", text)

    def test_run_main_comparison_knows_real_series_options(self) -> None:
        text = (ROOT / "scripts" / "run_main_comparison.py").read_text(
            encoding="utf-8"
        )
        for dataset in ("ecg5000_beatcurve", "solar_10min", "pedestrian_counts"):
            with self.subTest(dataset=dataset):
                self.assertIn(dataset, text)
        for option in (
            "--ecg5000-cache-dir",
            "--solar-10min-cache-dir",
            "--pedestrian-counts-cache-dir",
            "--solar-10min-series-index",
            "--pedestrian-counts-series-index",
        ):
            with self.subTest(option=option):
                self.assertIn(option, text)

    def test_real_series_slurm_script_runs_three_tasks_by_methods(self) -> None:
        text = (ROOT / "scripts" / "slurm_real_series_study.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("#SBATCH --array=0-17%6", text)
        self.assertIn("ecg5000_beatcurve,solar_10min,pedestrian_counts", text)
        self.assertIn("baseline,residual_onestep,gms_rfc,esn_10,esn_50,esn_100", text)
        self.assertIn("0,1,2,3,4,5,6,7,8,9", text)
        self.assertIn("--ecg5000-cache-dir", text)
        self.assertIn("--solar-10min-cache-dir", text)
        self.assertIn("--pedestrian-counts-cache-dir", text)
        self.assertIn("REAL_SERIES_DRY_RUN", text)

    def test_alpha_sweep_script_uses_unique_task_labels(self) -> None:
        script = ROOT / "scripts" / "slurm_long_xy_alpha_sweep.sh"
        text = script.read_text(encoding="utf-8")
        self.assertIn("LONG_XY_ALPHA_VALUES_CSV", text)
        self.assertIn("LONG_XY_DT_VALUES_CSV", text)
        self.assertIn("long_xy_alpha${alpha_tag}_dt${dt_tag}_s50", text)
        self.assertIn("--datasets long_range_xy", text)
        self.assertIn("--task-label \"$task_label\"", text)
        self.assertIn("LONG_XY_ALPHA_SWEEP_GAMMA", text)

    def test_paper_figures_accept_noise_description_for_figure5(self) -> None:
        script_path = ROOT / "scripts" / "make_paper_figures_v2.py"
        spec = importlib.util.spec_from_file_location(
            "make_paper_figures_v2", script_path
        )
        self.assertIsNotNone(spec)
        assert spec is not None and spec.loader is not None
        make_paper_figures_v2 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(make_paper_figures_v2)

        argv = [
            "make_paper_figures_v2.py",
            "--noise-records",
            "/tmp/noise/sweep_records.csv",
            "--noise-description",
            "q=0.02, MC=256, shots=exact",
        ]
        with patch("sys.argv", argv):
            args = make_paper_figures_v2._parse_args()

        self.assertEqual(args.noise_description, "q=0.02, MC=256, shots=exact")

    def test_paper_figures_load_split_noise_results_root(self) -> None:
        script_path = ROOT / "scripts" / "make_paper_figures_v2.py"
        spec = importlib.util.spec_from_file_location(
            "make_paper_figures_v2", script_path
        )
        self.assertIsNotNone(spec)
        assert spec is not None and spec.loader is not None
        make_paper_figures_v2 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(make_paper_figures_v2)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records_dir = root / "by_method" / "baseline" / "ising_dt030"
            records_dir.mkdir(parents=True)
            (records_dir / "sweep_records.csv").write_text(
                "\n".join(
                    [
                        "task_label,dataset,method,seed,tau_f,nmse,mse,mean_nmse,mean_log_nmse,best_epoch",
                        "ising_dt030,ising_nonintegrable,baseline,0,1,0.1,0.01,0.1,-1.0,0",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            argv = [
                "make_paper_figures_v2.py",
                "--noise-results-root",
                str(root),
            ]
            with patch("sys.argv", argv):
                args = make_paper_figures_v2._parse_args()
            records = make_paper_figures_v2._load_noise_records(args)

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["method"], "baseline")


if __name__ == "__main__":
    unittest.main()
