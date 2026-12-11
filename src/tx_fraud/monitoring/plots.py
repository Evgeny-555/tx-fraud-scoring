from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from tx_fraud.config import load_config

matplotlib.use("Agg")

PRIMARY_COLOR = "#2B5C8F"
SECONDARY_COLOR = "#C45B4D"
NEUTRAL_COLOR = "#6E7B8B"


def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.25, linewidth=0.7)
    ax.tick_params(labelsize=9)


def plot_pr_and_low_fpr(
    npz_path: Path,
    metrics_path: Path,
    out_path: Path,
) -> None:
    data = np.load(npz_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))["oot_metrics"]

    y_oot = data["y_oot"]
    lr_probs = data["lr_oot_probs"]
    champ_probs = data["champion_oot_probs"]

    lr_prec, lr_rec, _ = precision_recall_curve(y_oot, lr_probs)
    ch_prec, ch_rec, _ = precision_recall_curve(y_oot, champ_probs)
    lr_fpr, lr_tpr, _ = roc_curve(y_oot, lr_probs)
    ch_fpr, ch_tpr, _ = roc_curve(y_oot, champ_probs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)

    ax1.plot(
        ch_rec,
        ch_prec,
        color=PRIMARY_COLOR,
        linewidth=2.0,
        label=f"LightGBM + Platt (PR-AUC={metrics['lgbm_platt']['pr_auc']:.4f})",
    )
    ax1.plot(
        lr_rec,
        lr_prec,
        color=SECONDARY_COLOR,
        linewidth=1.8,
        linestyle="--",
        label=f"LogReg Baseline (PR-AUC={metrics['logreg_baseline']['pr_auc']:.4f})",
    )
    base_rate = float(np.mean(y_oot))
    ax1.axhline(
        base_rate,
        color=NEUTRAL_COLOR,
        linestyle=":",
        linewidth=1.2,
        label=f"Базовая доля фрода ({base_rate:.2%})",
    )
    ax1.set_title("Precision-Recall кривая (OOT)", fontsize=10, pad=8)
    ax1.set_xlabel("Recall", fontsize=9)
    ax1.set_ylabel("Precision", fontsize=9)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.02)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
    _style_axis(ax1)

    mask_ch = ch_fpr <= 0.025
    mask_lr = lr_fpr <= 0.025
    ax2.plot(
        ch_fpr[mask_ch] * 100.0,
        ch_tpr[mask_ch] * 100.0,
        color=PRIMARY_COLOR,
        linewidth=2.0,
        label="LightGBM + Platt",
    )
    ax2.plot(
        lr_fpr[mask_lr] * 100.0,
        lr_tpr[mask_lr] * 100.0,
        color=SECONDARY_COLOR,
        linewidth=1.8,
        linestyle="--",
        label="LogReg Baseline",
    )
    ax2.axvline(0.5, color=NEUTRAL_COLOR, linestyle=":", linewidth=1.2)
    ax2.axvline(1.0, color=NEUTRAL_COLOR, linestyle="-.", linewidth=1.0)

    r05_ch = metrics["lgbm_platt"]["recall_at_0_5pct_fpr"] * 100.0
    r10_ch = metrics["lgbm_platt"]["recall_at_1pct_fpr"] * 100.0
    ax2.scatter([0.5, 1.0], [r05_ch, r10_ch], color=PRIMARY_COLOR, zorder=5, s=28)
    ax2.annotate(f"{r05_ch:.1f}%", xy=(0.5, r05_ch), xytext=(0.56, r05_ch - 3.5), fontsize=8.5)
    ax2.annotate(f"{r10_ch:.1f}%", xy=(1.0, r10_ch), xytext=(1.06, r10_ch - 3.5), fontsize=8.5)

    ax2.set_title("Рабочая область низкого FPR (0% - 2% FPR)", fontsize=10, pad=8)
    ax2.set_xlabel("FPR (%)", fontsize=9)
    ax2.set_ylabel("Recall по фроду (%)", fontsize=9)
    ax2.set_xlim(0.0, 2.0)
    ax2.set_ylim(0.0, 60.0)
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")
    _style_axis(ax2)

    fig.suptitle(
        "LightGBM + Platt повышает Recall @ 0.5% FPR с 23.0% до 34.9% на OOT",
        fontsize=11,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_delayed_feedback(delayed_path: Path, out_path: Path) -> None:
    delayed = json.loads(delayed_path.read_text(encoding="utf-8"))
    keys = ["oracle_0d_delay", "delay_14d_naive", "delay_30d_naive", "delay_30d_censored"]
    labels = ["Oracle\n(0d delay)", "Naive\n14d delay", "Naive\n30d delay", "Censored\n30d drop"]

    pr_aucs = [delayed[k]["metrics"]["pr_auc"] for k in keys]
    rec_05 = [delayed[k]["metrics"]["recall_at_0_5pct_fpr"] for k in keys]
    net_savings = [delayed[k]["fixed_threshold_policy"]["net_savings_usd"] / 1000.0 for k in keys]
    briers = [delayed[k]["metrics"]["brier_score"] for k in keys]

    x = np.arange(len(keys))
    width = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)

    b1 = ax1.bar(x - width / 2, pr_aucs, width, color=PRIMARY_COLOR, label="PR-AUC")
    b2 = ax1.bar(x + width / 2, rec_05, width, color=SECONDARY_COLOR, label="Recall @ 0.5% FPR")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0.0, 0.68)
    ax1.set_ylabel("Метрика", fontsize=9)
    ax1.set_title("Качество детектирования при задержке меток (OOT)", fontsize=10, pad=8)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
    _style_axis(ax1)

    bars_net = ax2.bar(x, net_savings, width=0.5, color=PRIMARY_COLOR, label="Net Savings ($k)")
    for idx, bar in enumerate(bars_net):
        h = bar.get_height()
        ax2.annotate(
            f"${h:.1f}k\n(Brier {briers[idx]:.4f})",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=7.8,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0.0, 24.0)
    ax2.set_ylabel("Net Savings на фиксированном пороге ($k USD)", fontsize=9)
    ax2.set_title("Экономический эффект и стабильность калибровки", fontsize=10, pad=8)
    _style_axis(ax2)

    fig.suptitle(
        "Наивный delay 30d роняет PR-AUC (0.569 -> 0.220); maturity censoring возвращает 0.501",
        fontsize=11,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_latency_distribution(loadtest_path: Path, out_path: Path) -> None:
    lt = json.loads(loadtest_path.read_text(encoding="utf-8"))
    samples = np.asarray(lt["latencies_sample_ms"], dtype=np.float64)
    p50 = lt["client_latency_ms"]["p50"]
    p95 = lt["client_latency_ms"]["p95"]
    p99 = lt["client_latency_ms"]["p99"]
    rps = lt["throughput_rps"]
    conc = lt["concurrency"]

    upper = max(float(np.percentile(samples, 99.5)) * 1.15, p99 * 1.2)
    clipped = samples[samples <= upper]

    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=160)
    ax.hist(clipped, bins=40, color=PRIMARY_COLOR, alpha=0.82, edgecolor="white", linewidth=0.5)
    ax.axvline(p50, color=NEUTRAL_COLOR, linestyle="-", linewidth=1.6, label=f"p50 = {p50:.2f} ms")
    ax.axvline(
        p95, color=SECONDARY_COLOR, linestyle="--", linewidth=1.6, label=f"p95 = {p95:.2f} ms"
    )
    ax.axvline(
        p99, color=SECONDARY_COLOR, linestyle=":", linewidth=2.0, label=f"p99 = {p99:.2f} ms"
    )

    ax.set_title(
        f"Сквозная latency /score: p50={p50:.2f} ms, p99={p99:.2f} ms "
        f"при {rps:.1f} RPS (c={conc})",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Клиентская latency запроса (ms)", fontsize=9)
    ax.set_ylabel("Число запросов", fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    _style_axis(ax)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def generate_all_plots(config_path: str = "configs/config.yaml") -> list[str]:
    cfg = load_config(config_path)
    fig_dir = cfg.reports_dir / "figures"
    generated: list[str] = []

    p1 = fig_dir / "pr_recall_at_fpr.png"
    plot_pr_and_low_fpr(
        cfg.artifacts_dir / "oot_eval_scores.npz",
        cfg.reports_dir / "model_metrics.json",
        p1,
    )
    generated.append(str(p1))

    p2 = fig_dir / "delayed_feedback_degradation.png"
    plot_delayed_feedback(cfg.reports_dir / "delayed_feedback.json", p2)
    generated.append(str(p2))

    lt_path = cfg.reports_dir / "loadtest.json"
    if lt_path.exists():
        p3 = fig_dir / "latency_distribution.png"
        plot_latency_distribution(lt_path, p3)
        generated.append(str(p3))

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate evaluation and loadtest plots")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    paths = generate_all_plots(args.config)
    print(json.dumps({"generated_figures": paths}, indent=2))


if __name__ == "__main__":
    main()
