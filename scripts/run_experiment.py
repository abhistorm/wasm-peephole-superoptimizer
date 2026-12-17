#!/usr/bin/env python3
"""Run the benchmark suite, write results/results.json and render figures.

Usage:  python3 scripts/run_experiment.py
Search is seeded; synthesis is additionally time-budgeted, so borderline
benchmarks can differ slightly between machines.  results.json records
exactly what happened in the run that produced it.
"""

from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wasm_superopt.benchmarks import BENCHMARKS
from wasm_superopt.cost import program_cost
from wasm_superopt.optimizer import optimize

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main() -> None:
    rows = []
    started = time.perf_counter()
    for bench in BENCHMARKS:
        result = optimize(bench.program, seed=7)
        row = {
            "name": bench.name,
            "description": bench.description,
            "n_params": bench.n_params,
            "original_len": len(result.original),
            "baseline_len": len(result.baseline),
            "optimized_len": len(result.optimized),
            "original_cost": program_cost(result.original),
            "baseline_cost": program_cost(result.baseline),
            "optimized_cost": program_cost(result.optimized),
            "reduction": len(result.original) - len(result.optimized),
            "method": result.method,
            "search_seconds": round(result.search_seconds, 3),
            "candidates_evaluated": result.candidates_evaluated,
            "stochastic_iterations": result.stochastic_iterations,
            "verification_cases": result.verification.cases_checked,
            "verification_mismatches": result.verification.mismatches,
            "notes": result.notes,
            "original_wat": result.original.to_wat(),
            "optimized_wat": result.optimized.to_wat(),
        }
        rows.append(row)
        print(f"{bench.name:28s} {row['original_len']:2d} -> "
              f"baseline {row['baseline_len']:2d} -> "
              f"optimized {row['optimized_len']:2d}  ({row['method']})")

    n = len(rows)
    shortened = [r for r in rows if r["optimized_len"] < r["original_len"]]
    beats = [r for r in rows
             if (r["optimized_len"], r["optimized_cost"])
             < (r["baseline_len"], r["baseline_cost"])]
    summary = {
        "benchmarks": n,
        "shortened": len(shortened),
        "shortened_pct": round(100.0 * len(shortened) / n, 1),
        "beats_peephole_baseline": len(beats),
        "total_original_instructions": sum(r["original_len"] for r in rows),
        "total_baseline_instructions": sum(r["baseline_len"] for r in rows),
        "total_optimized_instructions": sum(r["optimized_len"] for r in rows),
        "mean_reduction_instructions": round(
            float(np.mean([r["reduction"] for r in rows])), 2),
        "mean_reduction_pct": round(float(np.mean(
            [100.0 * r["reduction"] / r["original_len"] for r in rows])), 1),
        "total_candidates_evaluated": sum(
            r["candidates_evaluated"] for r in rows),
        "total_verification_cases": sum(
            r["verification_cases"] for r in rows),
        "total_verification_mismatches": sum(
            r["verification_mismatches"] for r in rows),
        "total_search_seconds": round(
            sum(r["search_seconds"] for r in rows), 2),
        "wall_seconds": round(time.perf_counter() - started, 2),
    }
    print(json.dumps(summary, indent=2))

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "results.json"), "w") as fh:
        json.dump({"summary": summary, "benchmarks": rows}, fh, indent=2)

    _figures(rows)
    print("wrote results/results.json and docs/images/*.png")


def _figures(rows) -> None:
    os.makedirs(os.path.join(ROOT, "docs", "images"), exist_ok=True)
    names = [r["name"] for r in rows]

    # 1. Instruction count before / baseline / after, per benchmark.
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.barh(y - 0.27, [r["original_len"] for r in rows], height=0.27,
            label="original", color="#b0b0b0")
    ax.barh(y, [r["baseline_len"] for r in rows], height=0.27,
            label="peephole baseline", color="#e8a33d")
    ax.barh(y + 0.27, [r["optimized_len"] for r in rows], height=0.27,
            label="superoptimised", color="#2e7d5b")
    ax.set_yticks(y, names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("instructions")
    ax.set_title("Instruction count per benchmark")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "docs", "images",
                             "instruction_counts.png"), dpi=150)
    plt.close(fig)

    # 2. Reduction distribution + cumulative savings.
    reductions = np.array([r["reduction"] for r in rows])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    bins = np.arange(reductions.min(), reductions.max() + 2) - 0.5
    ax1.hist(reductions, bins=bins, color="#2e7d5b", edgecolor="white")
    ax1.set_xlabel("instructions saved per benchmark")
    ax1.set_ylabel("benchmarks")
    ax1.set_title("Reduction distribution")
    order = np.argsort(-reductions)
    ax2.plot(np.arange(1, len(rows) + 1),
             np.cumsum(reductions[order]), marker="o", color="#2e7d5b")
    ax2.set_xlabel("benchmarks (largest saving first)")
    ax2.set_ylabel("cumulative instructions saved")
    ax2.set_title("Cumulative savings")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "docs", "images",
                             "reduction_distribution.png"), dpi=150)
    plt.close(fig)

    # 3. Search time vs original program length.
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.scatter([r["original_len"] for r in rows],
               [r["search_seconds"] for r in rows],
               c=[r["candidates_evaluated"] for r in rows],
               cmap="viridis", s=70, edgecolors="black", linewidths=0.4)
    for r in rows:
        if r["search_seconds"] > 1.0:
            ax.annotate(r["name"], (r["original_len"], r["search_seconds"]),
                        fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("original program length (instructions)")
    ax.set_ylabel("search time (seconds)")
    ax.set_title("Search time vs program length (colour = candidates)")
    fig.colorbar(ax.collections[0], label="candidates evaluated")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "docs", "images",
                             "search_time.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
