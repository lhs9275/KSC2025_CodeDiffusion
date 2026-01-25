# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams, font_manager

# --- IEEE 스타일 글꼴 (Times 계열 우선) ---
def set_ieee_times_font():
    serif_candidates = ["Times New Roman", "Times", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"]
    cjk_candidates = ["Noto Sans CJK KR", "Noto Sans KR", "NanumGothic", "Malgun Gothic"]
    try:
        avail = {font_manager.FontProperties(fname=f).get_name()
                 for f in font_manager.findSystemFonts()}
    except Exception:
        avail = set()
    serif_pick = next((n for n in serif_candidates if n in avail), "DejaVu Serif")
    cjk_pick = next((n for n in cjk_candidates if n in avail), None)
    rcParams["font.family"] = [serif_pick] + ([cjk_pick] if cjk_pick else [])
    rcParams["font.size"] = 11
    rcParams["axes.unicode_minus"] = False

set_ieee_times_font()

# --- 데이터 ---
labels   = ["pass@1", "pass@3", "pass@5", "pass@10"]
baseline = np.array([35.29, 35.29, 35.29, 35.29])
codediff = np.array([31.37, 33.99, 34.81, 35.29])

# --- 콤보 차트: 막대(둘 다) + 선(둘 다) ---
fig, ax = plt.subplots(figsize=(8.0, 4.8))
x = np.arange(len(labels))
bar_w = 0.3
x_baseline = x - bar_w/2
x_codediff = x + bar_w/2

# 색상 사이클에서 두 색 사용(커스텀 색 지정 없음)
colors = plt.rcParams['axes.prop_cycle'].by_key().get('color', ['C0','C1','C2','C3'])
c0, c1 = colors[0], colors[1]

# 막대 (변수로 받아서 라벨 달 수 있게)
bars0 = ax.bar(x_baseline, baseline, width=bar_w, label="Baseline (bar)",
               alpha=0.40, color=c0, edgecolor=c0, linewidth=1.0, zorder=1)
bars1 = ax.bar(x_codediff, codediff, width=bar_w, label="CodeDiffusion (bar)",
               alpha=0.40, color=c1, edgecolor=c1, linewidth=1.0, zorder=1)

# 선
ax.plot(x, baseline, label="Baseline (line)",
        color=c0, marker="o", markersize=6,
        markerfacecolor="white", markeredgecolor=c0,
        linewidth=2.2, zorder=3)
ax.plot(x, codediff, label="CodeDiffusion (line)",
        color=c1, marker="o", markersize=6,
        markerfacecolor="white", markeredgecolor=c1,
        linewidth=2.2, zorder=3)

# 축/라벨/격자/범례
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Success Rate (%)")
ax.set_title("")

# y축 0~60, 10 단위 눈금
ax.set_ylim(0, 60)
ax.set_yticks(np.arange(0, 61, 10))

ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.6)
ax.legend(ncol=2)

# --- 막대 위 숫자 라벨 ---
def add_bar_labels(bars, fmt="{:.2f}%"):
    # y축 범위 기준으로 약간 띄우는 오프셋
    y_min, y_max = ax.get_ylim()
    dy = 0.015 * (y_max - y_min)  # 대략 축 높이의 1.5%
    for rect in bars:
        h = rect.get_height()
        x_center = rect.get_x() + rect.get_width() / 2
        ax.text(x_center, h + dy, fmt.format(h),
                ha="center", va="bottom", fontsize=9, zorder=4)

add_bar_labels(bars0)
add_bar_labels(bars1)

plt.tight_layout()
plt.savefig("pass_at_k_bars_lines_both_y10_to60_with_labels.png", dpi=300)
plt.close()