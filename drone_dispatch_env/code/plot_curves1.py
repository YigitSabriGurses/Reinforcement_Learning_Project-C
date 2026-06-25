import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os


def plot_comprehensive_curves():
    seeds = [42, 1337, 2026]
    all_rewards = []

    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Dyna-Q Learning Curves: Individual Seeds vs Combined', fontsize=16)

    # Her bir seed için ayrı ayrı grafikler
    for i, seed in enumerate(seeds):
        df = pd.read_csv(f"logs/dyna_q_seed{seed}.csv")
        smoothed = df['reward'].rolling(window=50, min_periods=1).mean()
        all_rewards.append(smoothed.values)

        row = i // 2
        col = i % 2
        axs[row, col].plot(df['episode'], smoothed, color='teal')
        axs[row, col].set_title(f'Seed {seed}')
        axs[row, col].set_xlabel('Episodes')
        axs[row, col].set_ylabel('Reward (Moving Avg)')
        axs[row, col].grid(True, linestyle='--', alpha=0.6)

    # 4. kareye Ortamala ve Standart Sapma grafiği (Senin attığın grafik)
    all_rewards = np.array(all_rewards)
    mean_rewards = np.mean(all_rewards, axis=0)
    std_rewards = np.std(all_rewards, axis=0)
    episodes = np.arange(len(mean_rewards))

    axs[1, 1].plot(episodes, mean_rewards, color='blue', label='Mean', linewidth=2)
    axs[1, 1].fill_between(episodes, mean_rewards - std_rewards, mean_rewards + std_rewards, color='blue', alpha=0.2,
                           label='±1 Std Dev')
    axs[1, 1].set_title('Combined (Mean ± Std Dev)')
    axs[1, 1].set_xlabel('Episodes')
    axs[1, 1].legend()
    axs[1, 1].grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.savefig("logs/comprehensive_learning_curve.png")
    print("Yeni grafik 'logs/comprehensive_learning_curve.png' olarak kaydedildi!")


if __name__ == "__main__":
    plot_comprehensive_curves()