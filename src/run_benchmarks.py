"""
SynthCG-AD & CF-CAD Complete Journal Benchmark Suite.

Reproduces and extends all empirical experiments using real LORIA/INRIA GeForce NOW
windows (`data/real_gfn_windows.csv`) and the empirically calibrated SynthCG-v1 corpus:
  1. Non-circular statistical realism validation (KS D, p-value, quantile RMSE, CDF R^2)
  2. Clean-training benchmark & ablation study (45,000 test windows, all 6 models)
  3. Per-attack detection breakdown (A1..A6 TPR & F1)
  4. Real LORIA/INRIA PCAP evaluation (Clean holdout FPR, all 3 real impairments, semi-real A1..A6)
  5. Subspace fusion weight sensitivity (beta_cpl in [0, 1]) on synthetic + real traffic
  6. Training contamination robustness (0%, 5%, 10%, 20% disjoint anomaly contamination)
  7. Session-level WAD horizon sensitivity (alpha = 0.8, p in {10, 20, 30})
  8. Single-core edge latency, CPU utilization (%), and memory footprint profiling

Outputs:
  - results/benchmark_results.json
  - results/journal_tables_report.txt
  - data/synthcg_v1_corpus.csv.gz
"""

from __future__ import annotations

import ctypes
import json
import os
import pickle
import time
import tracemalloc
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.mixture import GaussianMixture
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REAL_CSV = os.path.join(ROOT_DIR, "data", "real_gfn_windows.csv")
CORPUS_GZ = os.path.join(ROOT_DIR, "data", "synthcg_v1_corpus.csv.gz")
OUT_DIR = os.path.join(ROOT_DIR, "results")
JSON_OUT = os.path.join(OUT_DIR, "benchmark_results.json")
REPORT_TXT = os.path.join(OUT_DIR, "journal_tables_report.txt")

FEATURE_NAMES = [
    "f1_video_pps",
    "f2_video_mbps",
    "f3_video_pkt_bytes",
    "f4_video_iat_ms",
    "f5_video_iat_std_ms",
    "f6_audio_pps",
    "f7_tcp_mgmt_pps",
    "f8_syn_flow_ratio",
    "f9_input_pps",
    "f10_input_iat_ms",
    "f11_input_iat_std_ms",
    "f12_input_video_ratio",
    "f13_input_video_xcorr",
    "f14_mgmt_media_ratio",
]

ATTACK_LABELS = {
    0: "Benign",
    1: "A1 (UDP Amp)",
    2: "A2 (SYN Flood)",
    3: "A3 (Flow-Table)",
    4: "A4 (BW Starve)",
    5: "A5 (Jitter Inj)",
    6: "A6 (Multi-Vec)",
}

ALL_MODELS = [
    "Isolation Forest",
    "L-AE (14D MSE)",
    "Abl: 14D + Maha",
    "Kitsune (KitNET)",
    "Abl: Dual-Sub MSE",
    "CF-CAD (Proposed)",
]

LOG_LINES: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LOG_LINES.append(str(msg))


def get_process_rss_mb() -> float:
    """Query current process WorkingSetSize in MB using Windows API (or fallback)."""
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        handle = k32.GetCurrentProcess()
        if k32.K32GetProcessMemoryInfo(ctypes.c_void_p(handle), ctypes.byref(pmc), pmc.cb):
            return float(pmc.WorkingSetSize / (1024.0 * 1024.0))
    except Exception:
        pass
    return 0.0


def pin_single_core() -> bool:
    """Pin process to CPU core 0 on Windows for single-core edge latency profiling."""
    try:
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        return bool(ctypes.windll.kernel32.SetProcessAffinityMask(handle, 1))
    except Exception:
        return False


def inject_attack_on_windows(
    X_base: np.ndarray, attack_type: int, rng: np.random.Generator
) -> np.ndarray:
    X = X_base.copy()
    span = len(X)
    if span == 0 or attack_type == 0:
        return X

    if attack_type in (1, 6):  # A1: UDP Amplification Flood
        X[:, 0] += rng.normal(4200.0, 650.0, span)
        X[:, 2] = rng.normal(1400.0, 30.0, span)
        X[:, 1] = (X[:, 0] * X[:, 2] * 8.0) / 1e6
        X[:, 3] = 1000.0 / np.maximum(X[:, 0], 1.0)
        X[:, 12] *= 0.25

    if attack_type in (2, 6):  # A2: TCP SYN Flood
        X[:, 6] += rng.normal(850.0, 140.0, span)
        X[:, 7] = rng.uniform(0.65, 0.92, span)

    if attack_type in (3, 6):  # A3: Stealthy Flow-Table Exhaustion
        X[:, 7] = rng.uniform(0.28, 0.48, span)
        X[:, 6] += rng.normal(35.0, 8.0, span)
        X[:, 12] -= rng.uniform(0.22, 0.35, span)

    if attack_type in (4, 6):  # A4: Bandwidth Starvation
        X[:, 0] *= rng.uniform(0.22, 0.36, span)
        X[:, 1] = (X[:, 0] * X[:, 2] * 8.0) / 1e6
        X[:, 3] = 1000.0 / np.maximum(X[:, 0], 1.0)
        X[:, 12] *= 0.35

    if attack_type in (5, 6):  # A5: Stealthy Jitter Injection
        X[:, 4] *= rng.uniform(2.8, 4.2, span)
        X[:, 10] *= rng.uniform(1.8, 2.6, span)
        X[:, 12] = rng.uniform(-0.20, 0.15, span)

    X[:, 11] = X[:, 8] / np.maximum(X[:, 0], 1.0)
    tot_media = X[:, 0] + X[:, 5] + X[:, 8]
    X[:, 13] = X[:, 6] / np.maximum(tot_media, 1.0)
    return X


class EmpiricalGMMGenerator:
    """Fits a 4-component full-covariance GMM to real GeForce NOW captures."""

    def __init__(self, n_components: int = 4, random_state: int = 42):
        self.gmm = GaussianMixture(
            n_components=n_components, covariance_type="full", random_state=random_state
        )

    def fit(self, X_real: np.ndarray) -> None:
        self.gmm.fit(X_real)

    def sample_session(
        self,
        attack_type: int = 0,
        n_windows: int = 100,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if rng is None:
            rng = np.random.default_rng(42)
        X, _ = self.gmm.sample(n_windows)
        X[:, 0] = np.clip(X[:, 0], 120.0, 3600.0)
        X[:, 2] = np.clip(X[:, 2], 500.0, 1460.0)
        X[:, 1] = (X[:, 0] * X[:, 2] * 8.0) / 1e6
        X[:, 3] = 1000.0 / X[:, 0]
        X[:, 4] = np.clip(X[:, 4], 0.05, 25.0)
        X[:, 5] = np.clip(X[:, 5], 10.0, 900.0)
        X[:, 6] = np.clip(X[:, 6], 0.0, 200.0)
        X[:, 7] = np.clip(X[:, 7], 0.0005, 0.05)
        X[:, 8] = np.clip(X[:, 8], 5.0, 400.0)
        X[:, 9] = 1000.0 / X[:, 8]
        X[:, 10] = np.clip(X[:, 10], 0.1, 80.0)
        X[:, 11] = X[:, 8] / X[:, 0]
        X[:, 12] = np.clip(X[:, 12], -0.95, 0.98)
        X[:, 13] = X[:, 6] / np.maximum(X[:, 0] + X[:, 5] + X[:, 8], 1.0)

        y_win = np.zeros(n_windows, dtype=int)
        if attack_type != 0:
            start, end = int(n_windows * 0.30), int(n_windows * 0.75)
            y_win[start:end] = attack_type
            X[start:end] = inject_attack_on_windows(X[start:end], attack_type, rng)
        return X, y_win


def _count_mlp_params(mlp: MLPRegressor) -> int:
    return int(
        sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)
    )


class JournalDetectorSuite:
    def __init__(self, beta_cpl: float = 0.55, percentile_q: float = 0.962):
        self.beta_cpl = beta_cpl
        self.percentile_q = percentile_q
        self.scaler = StandardScaler()

        self.iforest = IsolationForest(
            n_estimators=100, contamination=0.05, random_state=42
        )
        self.lae = MLPRegressor(
            hidden_layer_sizes=(8,),
            activation="tanh",
            max_iter=500,
            early_stopping=True,
            random_state=42,
        )

        self.kit_subs = [
            MLPRegressor(hidden_layer_sizes=(3,), activation="tanh", max_iter=400, early_stopping=True, random_state=42),
            MLPRegressor(hidden_layer_sizes=(3,), activation="tanh", max_iter=400, early_stopping=True, random_state=43),
            MLPRegressor(hidden_layer_sizes=(2,), activation="tanh", max_iter=400, early_stopping=True, random_state=44),
        ]
        self.kit_out = MLPRegressor(
            hidden_layer_sizes=(2,),
            activation="tanh",
            max_iter=400,
            early_stopping=True,
            random_state=45,
        )

        self.ae_vol = MLPRegressor(
            hidden_layer_sizes=(4,),
            activation="tanh",
            max_iter=500,
            early_stopping=True,
            random_state=46,
        )
        self.ae_cpl = MLPRegressor(
            hidden_layer_sizes=(3,),
            activation="tanh",
            max_iter=500,
            early_stopping=True,
            random_state=47,
        )
        self.thresholds: dict[str, float] = {}

    def _fuse_scores(self, e_vol, e_cpl, mu_v, sd_v, mu_c, sd_c):
        zv = (e_vol - mu_v) / sd_v
        zc = (e_cpl - mu_c) / sd_c
        w_v, w_c = (1.0 - self.beta_cpl), self.beta_cpl
        return w_v * zv + w_c * zc + 0.35 * np.maximum(zv, zc)

    def fit(self, X_train: np.ndarray) -> None:
        Xs = self.scaler.fit_transform(X_train)
        self.iforest.fit(Xs)

        self.lae.fit(Xs, Xs)
        res_lae = Xs - self.lae.predict(Xs)
        lae_mse = np.mean(res_lae ** 2, axis=1)
        self.cov_14_inv = np.linalg.pinv(np.cov(res_lae, rowvar=False) + 1e-4 * np.eye(14))
        lae_maha = np.einsum("bi,ij,bj->b", res_lae, self.cov_14_inv, res_lae) / 14.0

        self.thresholds["L-AE (14D MSE)"] = float(np.quantile(lae_mse, self.percentile_q))
        self.thresholds["Abl: 14D + Maha"] = float(np.quantile(lae_maha, self.percentile_q))

        slices = [slice(0, 5), slice(5, 10), slice(10, 14)]
        sub_errs = []
        for ae, sl in zip(self.kit_subs, slices):
            ae.fit(Xs[:, sl], Xs[:, sl])
            sub_errs.append(np.sqrt(np.mean((Xs[:, sl] - ae.predict(Xs[:, sl])) ** 2, axis=1)))
        S_mat = np.column_stack(sub_errs)
        self.kit_out.fit(S_mat, S_mat)
        kit_err = np.mean((S_mat - self.kit_out.predict(S_mat)) ** 2, axis=1)
        self.thresholds["Kitsune (KitNET)"] = float(np.quantile(kit_err, self.percentile_q))

        X_vol, X_cpl = Xs[:, :8], Xs[:, 8:]
        self.ae_vol.fit(X_vol, X_vol)
        self.ae_cpl.fit(X_cpl, X_cpl)

        res_vol = X_vol - self.ae_vol.predict(X_vol)
        res_cpl = X_cpl - self.ae_cpl.predict(X_cpl)
        self.cov_cpl_inv = np.linalg.pinv(np.cov(res_cpl, rowvar=False) + 1e-4 * np.eye(6))

        e_vol = np.mean(res_vol ** 2, axis=1)
        e_cpl_mse = np.mean(res_cpl ** 2, axis=1)
        e_cpl_maha = np.einsum("bi,ij,bj->b", res_cpl, self.cov_cpl_inv, res_cpl) / 6.0

        self.vol_stats = (float(np.mean(e_vol)), float(np.std(e_vol) + 1e-6))
        self.cpl_mse_stats = (float(np.mean(e_cpl_mse)), float(np.std(e_cpl_mse) + 1e-6))
        self.cpl_maha_stats = (float(np.mean(e_cpl_maha)), float(np.std(e_cpl_maha) + 1e-6))

        score_dual_mse = self._fuse_scores(e_vol, e_cpl_mse, *self.vol_stats, *self.cpl_mse_stats)
        score_cf_cad = self._fuse_scores(e_vol, e_cpl_maha, *self.vol_stats, *self.cpl_maha_stats)

        self.thresholds["Abl: Dual-Sub MSE"] = float(np.quantile(score_dual_mse, self.percentile_q))
        self.thresholds["CF-CAD (Proposed)"] = float(np.quantile(score_cf_cad, self.percentile_q))

    def score_and_predict(self, X_test: np.ndarray) -> tuple[dict, dict]:
        Xs = self.scaler.transform(X_test)
        scores, preds = {}, {}

        scores["Isolation Forest"] = -self.iforest.decision_function(Xs)
        preds["Isolation Forest"] = (self.iforest.predict(Xs) == -1).astype(int)

        res_lae = Xs - self.lae.predict(Xs)
        lae_mse = np.mean(res_lae ** 2, axis=1)
        lae_maha = np.einsum("bi,ij,bj->b", res_lae, self.cov_14_inv, res_lae) / 14.0
        scores["L-AE (14D MSE)"] = lae_mse
        preds["L-AE (14D MSE)"] = (lae_mse > self.thresholds["L-AE (14D MSE)"]).astype(int)
        scores["Abl: 14D + Maha"] = lae_maha
        preds["Abl: 14D + Maha"] = (lae_maha > self.thresholds["Abl: 14D + Maha"]).astype(int)

        slices = [slice(0, 5), slice(5, 10), slice(10, 14)]
        sub_errs = [
            np.sqrt(np.mean((Xs[:, sl] - ae.predict(Xs[:, sl])) ** 2, axis=1))
            for ae, sl in zip(self.kit_subs, slices)
        ]
        S_mat = np.column_stack(sub_errs)
        kit_err = np.mean((S_mat - self.kit_out.predict(S_mat)) ** 2, axis=1)
        scores["Kitsune (KitNET)"] = kit_err
        preds["Kitsune (KitNET)"] = (kit_err > self.thresholds["Kitsune (KitNET)"]).astype(int)

        X_vol, X_cpl = Xs[:, :8], Xs[:, 8:]
        res_vol = X_vol - self.ae_vol.predict(X_vol)
        res_cpl = X_cpl - self.ae_cpl.predict(X_cpl)
        e_vol = np.mean(res_vol ** 2, axis=1)
        e_cpl_mse = np.mean(res_cpl ** 2, axis=1)
        e_cpl_maha = np.einsum("bi,ij,bj->b", res_cpl, self.cov_cpl_inv, res_cpl) / 6.0

        score_dual_mse = self._fuse_scores(e_vol, e_cpl_mse, *self.vol_stats, *self.cpl_mse_stats)
        score_cf_cad = self._fuse_scores(e_vol, e_cpl_maha, *self.vol_stats, *self.cpl_maha_stats)

        scores["Abl: Dual-Sub MSE"] = score_dual_mse
        preds["Abl: Dual-Sub MSE"] = (score_dual_mse > self.thresholds["Abl: Dual-Sub MSE"]).astype(int)
        scores["CF-CAD (Proposed)"] = score_cf_cad
        preds["CF-CAD (Proposed)"] = (score_cf_cad > self.thresholds["CF-CAD (Proposed)"]).astype(int)

        return scores, preds

    def profile_resources(self, X_sample: np.ndarray, n_iters: int = 500) -> dict:
        """Profile single-core batch=1 latency, CPU load, parameters, and memory footprint."""
        pin_single_core()
        Xs = self.scaler.transform(X_sample[:n_iters])
        slices = [slice(0, 5), slice(5, 10), slice(10, 14)]

        model_artifacts = {
            "Isolation Forest": (self.iforest, 0),
            "L-AE (14D MSE)": (self.lae, _count_mlp_params(self.lae)),
            "Abl: 14D + Maha": ((self.lae, self.cov_14_inv), _count_mlp_params(self.lae)),
            "Kitsune (KitNET)": (
                (self.kit_subs, self.kit_out),
                sum(_count_mlp_params(a) for a in self.kit_subs) + _count_mlp_params(self.kit_out),
            ),
            "Abl: Dual-Sub MSE": (
                (self.ae_vol, self.ae_cpl, self.vol_stats, self.cpl_mse_stats),
                _count_mlp_params(self.ae_vol) + _count_mlp_params(self.ae_cpl),
            ),
            "CF-CAD (Proposed)": (
                (self.ae_vol, self.ae_cpl, self.cov_cpl_inv, self.vol_stats, self.cpl_maha_stats),
                _count_mlp_params(self.ae_vol) + _count_mlp_params(self.ae_cpl),
            ),
        }

        profile = {}
        for name in ALL_MODELS:
            # Warmup
            for i in range(25):
                x1 = Xs[i : i + 1]
                self._score_one(name, x1, slices)

            tracemalloc.start()
            t_cpu0 = time.process_time()
            times_us = []
            for i in range(n_iters):
                x1 = Xs[i : i + 1]
                t0 = time.perf_counter()
                self._score_one(name, x1, slices)
                times_us.append((time.perf_counter() - t0) * 1e6)
            cpu_elapsed = time.process_time() - t_cpu0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            mean_us = float(np.mean(times_us))
            p95_us = float(np.percentile(times_us, 95))
            p99_us = float(np.percentile(times_us, 99))
            wall_total_s = float(np.sum(times_us) / 1e6)
            # Single-core CPU duty cycle to serve 100 concurrent sessions (1,000 windows/s)
            cpu_load_100sess_pct = float(min(100.0, (mean_us / 1e6) * 1000.0 * 100.0))
            max_win_per_s = float(1e6 / mean_us) if mean_us > 0 else 0.0
            max_sess_per_core = float(max_win_per_s / 10.0)

            art, n_params = model_artifacts[name]
            state_kb = float(len(pickle.dumps(art)) / 1024.0)

            profile[name] = {
                "mean_us": round(mean_us, 1),
                "p95_us": round(p95_us, 1),
                "p99_us": round(p99_us, 1),
                "cpu_duty_100sess_pct": round(cpu_load_100sess_pct, 2),
                "cpu_saturation_ratio": round(float(cpu_elapsed / max(wall_total_s, 1e-9)), 3),
                "max_windows_per_sec_core": round(max_win_per_s, 1),
                "max_sessions_per_core": round(max_sess_per_core, 1),
                "neural_params": int(n_params),
                "state_footprint_kb": round(state_kb, 2),
                "peak_infer_heap_kb": round(float(peak_bytes / 1024.0), 2),
                "process_rss_mb": round(get_process_rss_mb(), 2),
            }
        return profile

    def _score_one(self, name: str, x1: np.ndarray, slices: list[slice]) -> float:
        if name == "Isolation Forest":
            return float(-self.iforest.decision_function(x1).item())
        if name == "L-AE (14D MSE)":
            rv = x1 - self.lae.predict(x1)
            return float(np.mean(rv ** 2))
        if name == "Abl: 14D + Maha":
            rv = x1 - self.lae.predict(x1)
            return float((rv @ self.cov_14_inv @ rv.T).item() / 14.0)
        if name == "Kitsune (KitNET)":
            s = np.column_stack([
                np.sqrt(np.mean((x1[:, sl] - ae.predict(x1[:, sl])) ** 2, axis=1))
                for ae, sl in zip(self.kit_subs, slices)
            ])
            return float(np.mean((s - self.kit_out.predict(s)) ** 2))
        xv, xc = x1[:, :8], x1[:, 8:]
        rv = xv - self.ae_vol.predict(xv)
        rc = xc - self.ae_cpl.predict(xc)
        e_v = float(np.mean(rv ** 2))
        if name == "Abl: Dual-Sub MSE":
            e_c = float(np.mean(rc ** 2))
            zv = (e_v - self.vol_stats[0]) / self.vol_stats[1]
            zc = (e_c - self.cpl_mse_stats[0]) / self.cpl_mse_stats[1]
        else:
            e_c = float((rc @ self.cov_cpl_inv @ rc.T).item() / 6.0)
            zv = (e_v - self.vol_stats[0]) / self.vol_stats[1]
            zc = (e_c - self.cpl_maha_stats[0]) / self.cpl_maha_stats[1]
        return float((1.0 - self.beta_cpl) * zv + self.beta_cpl * zc + 0.35 * max(zv, zc))


def compute_wad_session_f1(
    session_preds: list[np.ndarray],
    session_labels: list[np.ndarray],
    p: int = 20,
    alpha: float = 0.8,
) -> float:
    y_true_sess, y_pred_sess = [], []
    kernel = np.ones(p) / p
    for yp, yt in zip(session_preds, session_labels):
        y_true_sess.append(int(np.any(yt > 0)))
        if len(yp) >= p:
            rolling = np.convolve(yp, kernel, mode="valid")
            y_pred_sess.append(int(np.any(rolling >= alpha)))
        else:
            y_pred_sess.append(int(np.mean(yp) >= alpha))
    return float(f1_score(y_true_sess, y_pred_sess, zero_division=0))


def _downsample_curve(x: np.ndarray, y: np.ndarray, n_pts: int = 180) -> dict:
    if len(x) <= n_pts:
        return {"x": [round(float(v), 5) for v in x], "y": [round(float(v), 5) for v in y]}
    idx = np.linspace(0, len(x) - 1, n_pts, dtype=int)
    return {"x": [round(float(x[i]), 5) for i in idx], "y": [round(float(y[i]), 5) for i in idx]}


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(42)

    real_df = pd.read_csv(REAL_CSV)
    real_clean = real_df[real_df["condition"] == "real_clean"].reset_index(drop=True)

    # Stratified per-session 70/30 split across clean GeForce NOW captures
    cal_parts, hold_parts = [], []
    for _, grp in real_clean.groupby("source_file"):
        idx = rng.permutation(len(grp))
        cut = int(len(grp) * 0.70)
        cal_parts.append(grp.iloc[idx[:cut]])
        hold_parts.append(grp.iloc[idx[cut:]])
    real_cal_df = pd.concat(cal_parts, ignore_index=True)
    real_hold_df = pd.concat(hold_parts, ignore_index=True)
    real_cal_X = real_cal_df[FEATURE_NAMES].to_numpy()
    real_holdout_X = real_hold_df[FEATURE_NAMES].to_numpy()

    log(f"Loaded {len(real_df)} real GeForce NOW windows (Clean Train={len(real_cal_df)}, Clean Holdout={len(real_holdout_X)}).")
    gen = EmpiricalGMMGenerator(n_components=4, random_state=42)
    gen.fit(real_cal_X)

    # 1. KS & Realism Validation + ECDF Export
    log("\n" + "=" * 84)
    log("TABLE III: NON-CIRCULAR REALISM VALIDATION (HELD-OUT REAL GFN VS. SYNTHCG-V1)")
    log("=" * 84)
    n_ks = min(500, len(real_holdout_X))
    r_idx = rng.choice(len(real_holdout_X), n_ks, replace=False)
    r_sub = real_holdout_X[r_idx]
    s_sessions = [gen.sample_session(attack_type=0, n_windows=100, rng=rng) for _ in range(n_ks)]
    s_sub = np.array([s[0][rng.integers(0, 100)] for s in s_sessions])

    ks_results = []
    ecdf_curves = {}
    for name, key, col_idx in [
        ("Downstream Video IAT (ms)", "video_iat_ms", 3),
        ("Upstream User Input IAT (ms)", "input_iat_ms", 9),
        ("Downstream Video Throughput (Mbps)", "video_mbps", 1),
    ]:
        rv, sv = r_sub[:, col_idx], s_sub[:, col_idx]
        ks_d, p_val = stats.ks_2samp(rv, sv)
        q = np.linspace(0.05, 0.95, 100)
        rq, sq = np.quantile(rv, q), np.quantile(sv, q)
        r2 = float((1.0 - np.sum((rq - sq) ** 2) / np.sum((rq - np.mean(rq)) ** 2)) * 100.0)
        rmse = float(np.sqrt(np.mean((rq - sq) ** 2)))
        log(f"{name:36s} | N={n_ks} | KS D={ks_d:.4f} | p={p_val:.4f} | RMSE={rmse:.4f} | CDF R^2={r2:.2f}%")
        ks_results.append({
            "metric": name,
            "key": key,
            "N": n_ks,
            "ks_d": round(float(ks_d), 4),
            "p_value": round(float(p_val), 4),
            "rmse": round(rmse, 4),
            "cdf_r2_pct": round(r2, 2),
        })
        r_sorted = np.sort(rv)
        s_sorted = np.sort(sv)
        y_ecdf = np.linspace(1.0 / n_ks, 1.0, n_ks)
        ecdf_curves[key] = {
            "real_x": [round(float(v), 4) for v in r_sorted[::2]],
            "real_y": [round(float(v), 4) for v in y_ecdf[::2]],
            "synth_x": [round(float(v), 4) for v in s_sorted[::2]],
            "synth_y": [round(float(v), 4) for v in y_ecdf[::2]],
        }

    # 2. Generate 800-Session SynthCG-v1 Corpus & Save Compressed CSV
    benign_list = [gen.sample_session(attack_type=0, n_windows=100, rng=rng) for _ in range(500)]
    anom_list = []
    for atk in range(1, 7):
        for _ in range(50):
            anom_list.append(gen.sample_session(attack_type=atk, n_windows=100, rng=rng))

    X_train = np.vstack([s[0] for s in benign_list[:350]])
    test_sessions = benign_list[350:] + anom_list
    X_test = np.vstack([s[0] for s in test_sessions])
    y_test_raw = np.concatenate([s[1] for s in test_sessions])
    y_test_bin = (y_test_raw > 0).astype(int)

    # Save reproducible SynthCG-v1 corpus
    corpus_frames = []
    for sid, (sx, sy) in enumerate(benign_list[:350]):
        df_s = pd.DataFrame(sx, columns=FEATURE_NAMES)
        df_s.insert(0, "session_id", sid)
        df_s.insert(1, "split", "train_benign")
        df_s["attack_type"] = sy
        corpus_frames.append(df_s)
    for sid_offset, (sx, sy) in enumerate(test_sessions, start=350):
        df_s = pd.DataFrame(sx, columns=FEATURE_NAMES)
        df_s.insert(0, "session_id", sid_offset)
        df_s.insert(1, "split", "test")
        df_s["attack_type"] = sy
        corpus_frames.append(df_s)
    pd.concat(corpus_frames, ignore_index=True).to_csv(CORPUS_GZ, index=False, compression="gzip")

    # 3. Clean-Training Benchmark, WAD Horizons, ROC/PR Curves, and Resource Profiling
    log("\n" + "=" * 84)
    log("TABLE IV & V & IX: CLEAN-TRAINING BENCHMARK, ABLATIONS, WAD HORIZONS & LATENCY")
    log("=" * 84)
    suite = JournalDetectorSuite(beta_cpl=0.55, percentile_q=0.962)
    suite.fit(X_train)
    scores, preds = suite.score_and_predict(X_test)
    resources = suite.profile_resources(X_test, n_iters=500)

    main_bench = {}
    wad_horizons = {}
    roc_curves = {}
    pr_curves = {}
    s_lbls = [s[1] for s in test_sessions]

    for m_name in ALL_MODELS:
        yp = preds[m_name]
        sc = scores[m_name]
        prec = float(precision_score(y_test_bin, yp, zero_division=0))
        rec = float(recall_score(y_test_bin, yp, zero_division=0))
        f1 = float(f1_score(y_test_bin, yp, zero_division=0))
        mcc = float(matthews_corrcoef(y_test_bin, yp))
        auroc = float(roc_auc_score(y_test_bin, sc))
        auprc = float(average_precision_score(y_test_bin, sc))
        s_preds = [yp[i * 100 : (i + 1) * 100] for i in range(len(test_sessions))]

        wad_map = {
            p: round(compute_wad_session_f1(s_preds, s_lbls, p=p, alpha=0.8), 3)
            for p in (10, 20, 30)
        }
        wad_horizons[m_name] = wad_map
        res_m = resources[m_name]
        main_bench[m_name] = {
            "precision": round(prec, 3),
            "recall": round(rec, 3),
            "f1": round(f1, 3),
            "mcc": round(mcc, 3),
            "auroc": round(auroc, 3),
            "auprc": round(auprc, 3),
            "wad10_f1": wad_map[10],
            "wad20_f1": wad_map[20],
            "wad30_f1": wad_map[30],
            **res_m,
        }
        log(
            f"{m_name:19s} | P={prec:.3f} R={rec:.3f} F1={f1:.3f} MCC={mcc:.3f} | "
            f"AUROC={auroc:.3f} AUPRC={auprc:.3f} | WAD(10/20/30)={wad_map[10]:.3f}/{wad_map[20]:.3f}/{wad_map[30]:.3f} | "
            f"Lat={res_m['mean_us']:.1f}/{res_m['p95_us']:.1f} us | CPU@100s={res_m['cpu_duty_100sess_pct']:.2f}% | "
            f"Params={res_m['neural_params']} State={res_m['state_footprint_kb']:.2f}KB"
        )

        fpr_arr, tpr_arr, _ = roc_curve(y_test_bin, sc)
        p_arr, r_arr, _ = precision_recall_curve(y_test_bin, sc)
        roc_curves[m_name] = _downsample_curve(fpr_arr, tpr_arr)
        pr_curves[m_name] = _downsample_curve(r_arr, p_arr)

    # 4. Per-Attack Breakdown (All 6 Models: TPR and F1 against clean test windows)
    log("\n" + "=" * 84)
    log("TABLE V: PER-ATTACK DETECTION RATE (TPR / RECALL) & CLASS F1 ACROSS A1..A6")
    log("=" * 84)
    per_attack = {}
    ben_idx = np.where(y_test_raw == 0)[0]
    for atk in range(1, 7):
        idx_a = np.where(y_test_raw == atk)[0]
        idx_bin = np.concatenate([ben_idx, idx_a])
        y_sub_true = (y_test_raw[idx_bin] > 0).astype(int)
        per_attack[ATTACK_LABELS[atk]] = {}
        row = f"{ATTACK_LABELS[atk]:15s} | "
        for m_name in ALL_MODELS:
            tpr_a = float(np.mean(preds[m_name][idx_a]))
            f1_a = float(f1_score(y_sub_true, preds[m_name][idx_bin], zero_division=0))
            per_attack[ATTACK_LABELS[atk]][m_name] = {
                "tpr": round(tpr_a, 3),
                "f1_vs_benign": round(f1_a, 3),
            }
            row += f"{m_name[:9]}={tpr_a:.3f} | "
        log(row)

    # 5. Real LORIA/INRIA PCAP Validation (ALL 6 models, ALL slices including real_jitter & Semi-Real A4)
    log("\n" + "=" * 84)
    log("TABLE VI: COMPLETE VALIDATION ON REAL LORIA/INRIA GEFORCE NOW PCAPS (ALL 6 MODELS)")
    log("=" * 84)
    real_suite = JournalDetectorSuite(beta_cpl=0.55, percentile_q=0.962)
    real_suite.fit(real_cal_X)
    _, real_clean_preds = real_suite.score_and_predict(real_holdout_X)

    real_validation = {
        "clean_holdout_fpr_pct": {
            m: round(float(np.mean(real_clean_preds[m]) * 100.0), 2) for m in ALL_MODELS
        },
        "real_impairments": {},
        "semi_real_attacks": {},
    }
    log("Clean Holdout FPR (N=1200): " + str(real_validation["clean_holdout_fpr_pct"]))

    for cond in ["real_jitter", "real_bw_throttle", "real_latency"]:
        sub_c = real_df[real_df["condition"] == cond][FEATURE_NAMES].to_numpy()
        _, c_preds = real_suite.score_and_predict(sub_c)
        real_validation["real_impairments"][cond] = {
            "N": int(len(sub_c)),
            "rates": {m: round(float(np.mean(c_preds[m])), 3) for m in ALL_MODELS},
        }
        log(f"{cond:16s} (N={len(sub_c):4d}): " + str(real_validation["real_impairments"][cond]["rates"]))

    for atk in range(1, 7):
        X_semi_atk = inject_attack_on_windows(real_holdout_X, atk, rng)
        _, s_preds = real_suite.score_and_predict(X_semi_atk)
        lbl = ATTACK_LABELS[atk]
        real_validation["semi_real_attacks"][lbl] = {
            "N": int(len(X_semi_atk)),
            "rates": {m: round(float(np.mean(s_preds[m])), 3) for m in ALL_MODELS},
        }
        log(f"Semi-Real {lbl:15s} (N={len(X_semi_atk):4d}): " + str(real_validation["semi_real_attacks"][lbl]["rates"]))

    # 6. Subspace Fusion Weight Sensitivity (Synthetic + Real Holdout FPR)
    log("\n" + "=" * 84)
    log("TABLE VII: SUBSPACE FUSION WEIGHT SENSITIVITY (BETA_CPL)")
    log("=" * 84)
    betas = [0.0, 0.25, 0.45, 0.55, 0.65, 0.75, 1.0]
    beta_sweep = []
    for b in betas:
        bsuite = JournalDetectorSuite(beta_cpl=b, percentile_q=0.962)
        bsuite.fit(X_train)
        _, bp = bsuite.score_and_predict(X_test)
        f1_b = float(f1_score(y_test_bin, bp["CF-CAD (Proposed)"]))
        a5_b = float(np.mean(bp["CF-CAD (Proposed)"][y_test_raw == 5]))

        br_suite = JournalDetectorSuite(beta_cpl=b, percentile_q=0.962)
        br_suite.fit(real_cal_X)
        _, br_clean = br_suite.score_and_predict(real_holdout_X)
        real_fpr_b = float(np.mean(br_clean["CF-CAD (Proposed)"]) * 100.0)
        lat_sub = real_df[real_df["condition"] == "real_latency"][FEATURE_NAMES].to_numpy()
        _, br_lat = br_suite.score_and_predict(lat_sub)
        real_lat_b = float(np.mean(br_lat["CF-CAD (Proposed)"]))

        beta_sweep.append({
            "beta_cpl": round(b, 2),
            "overall_f1": round(f1_b, 3),
            "a5_tpr": round(a5_b, 3),
            "real_clean_fpr_pct": round(real_fpr_b, 2),
            "real_latency_tpr": round(real_lat_b, 3),
        })
        log(
            f"beta_cpl={b:.2f} | Synth F1={f1_b:.3f} | A5 TPR={a5_b:.3f} | "
            f"Real FPR={real_fpr_b:.2f}% | Real Lat TPR={real_lat_b:.3f}"
        )

    # 7. Training Contamination Robustness (0%, 5%, 10%, 20% using disjoint anomaly pool)
    log("\n" + "=" * 84)
    log("TABLE VIII: TRAINING CONTAMINATION ROBUSTNESS (0%, 5%, 10%, 20% — FIXED THRESHOLDS)")
    log("=" * 84)
    rng_contam = np.random.default_rng(999)
    gen_c = EmpiricalGMMGenerator(n_components=4, random_state=999)
    gen_c.fit(real_cal_X)
    contam_anoms = np.vstack([
        s[0][s[1] > 0]
        for atk in range(1, 7)
        for _ in range(40)
        for s in [gen_c.sample_session(attack_type=atk, n_windows=100, rng=rng_contam)]
    ])

    contamination_results = {}
    for pct in [0.00, 0.05, 0.10, 0.20]:
        pct_key = f"{int(pct * 100)}%"
        n_tot = len(X_train)
        n_anom = int(round(n_tot * pct))
        n_ben = n_tot - n_anom
        idx_b = rng_contam.choice(n_tot, n_ben, replace=False)
        if n_anom > 0:
            idx_a = rng_contam.choice(len(contam_anoms), n_anom, replace=False)
            X_tr_c = np.vstack([X_train[idx_b], contam_anoms[idx_a]])
        else:
            X_tr_c = X_train

        cs = JournalDetectorSuite(beta_cpl=0.55, percentile_q=0.962)
        cs.fit(X_tr_c)
        csc, cpr = cs.score_and_predict(X_test)
        contamination_results[pct_key] = {}
        log(f"--- Contamination {pct_key} (benign={n_ben}, anom={n_anom}) ---")
        for m_name in ALL_MODELS:
            yp_c = cpr[m_name]
            sc_c = csc[m_name]
            f1_c = float(f1_score(y_test_bin, yp_c, zero_division=0))
            mcc_c = float(matthews_corrcoef(y_test_bin, yp_c))
            auc_c = float(roc_auc_score(y_test_bin, sc_c))
            ap_c = float(average_precision_score(y_test_bin, sc_c))
            a5_c = float(np.mean(yp_c[y_test_raw == 5]))
            s_preds_c = [yp_c[i * 100 : (i + 1) * 100] for i in range(len(test_sessions))]
            wad_c = compute_wad_session_f1(s_preds_c, s_lbls, p=20, alpha=0.8)
            contamination_results[pct_key][m_name] = {
                "f1": round(f1_c, 3),
                "mcc": round(mcc_c, 3),
                "auroc": round(auc_c, 3),
                "auprc": round(ap_c, 3),
                "wad20_f1": round(wad_c, 3),
                "a5_tpr": round(a5_c, 3),
            }
            log(
                f"  {m_name:19s} | F1={f1_c:.3f} | MCC={mcc_c:.3f} | AUROC={auc_c:.3f} | "
                f"AUPRC={ap_c:.3f} | WAD20={wad_c:.3f} | A5={a5_c:.3f}"
            )

    # Save report and JSON
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES) + "\n")

    payload = {
        "metadata": {
            "real_total_windows": int(len(real_df)),
            "real_clean_train": int(len(real_cal_df)),
            "real_clean_holdout": int(len(real_holdout_X)),
            "synth_train_windows": int(len(X_train)),
            "synth_test_windows": int(len(X_test)),
            "beta_cpl": 0.55,
            "gamma": 0.35,
            "quantile_tau": 0.962,
            "wad_alpha": 0.8,
        },
        "ks_validation": ks_results,
        "ecdf_curves": ecdf_curves,
        "main_benchmark": main_bench,
        "wad_horizons": wad_horizons,
        "per_attack": per_attack,
        "real_validation": real_validation,
        "beta_sweep": beta_sweep,
        "contamination_robustness": contamination_results,
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
    }
    with open(JSON_OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nWrote {JSON_OUT}, {REPORT_TXT}, and {CORPUS_GZ}", flush=True)


if __name__ == "__main__":
    import sys
    if "--profile-only" in sys.argv and os.path.exists(JSON_OUT):
        df_c = pd.read_csv(CORPUS_GZ)
        X_tr = df_c[df_c["split"] == "train_benign"][FEATURE_NAMES].to_numpy()
        X_te = df_c[df_c["split"] == "test"][FEATURE_NAMES].to_numpy()
        s = JournalDetectorSuite(beta_cpl=0.55, percentile_q=0.962)
        s.fit(X_tr)
        prof = s.profile_resources(X_te, n_iters=500)
        with open(JSON_OUT, encoding="utf-8") as f:
            payload = json.load(f)
        for m_name, res_m in prof.items():
            payload["main_benchmark"][m_name].update(res_m)
        with open(JSON_OUT, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print("Updated resource profile in", JSON_OUT)
    else:
        main()
