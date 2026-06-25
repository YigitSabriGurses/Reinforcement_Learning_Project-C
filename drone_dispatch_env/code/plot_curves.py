import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os


def plot_learning_curves():
    seeds = [42, 1337, 2026]
    all_rewards = []

    # Verileri topla
    for seed in seeds:
        df = pd.read_csv(f"logs/dyna_q_seed{seed}.csv")
        # Grafiğin çok zikzaklı olmaması için 50 bölümlük hareketli ortalama (moving average) alıyoruz
        smoothed = df['reward'].rolling(window=50, min_periods=1).mean()
        all_rewards.append(smoothed.values)

    all_rewards = np.array(all_rewards)
    mean_rewards = np.mean(all_rewards, axis=0)
    std_rewards = np.std(all_rewards, axis=0)
    episodes = np.arange(len(mean_rewards))

    # Grafiği Çiz (Ortalama ± Standart Sapma)
    plt.figure(figsize=(10, 6))
    plt.plot(episodes, mean_rewards, label='Dyna-Q Mean Reward', color='blue', linewidth=2)
    plt.fill_between(episodes, mean_rewards - std_rewards, mean_rewards + std_rewards, color='blue', alpha=0.2,
                     label='± 1 Std Dev')

    plt.title("Dyna-Q Learning Curve (Averaged over 3 seeds)")
    plt.xlabel("Episodes")
    plt.ylabel("Moving Average Reward")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()

    plt.savefig("logs/learning_curve.png")
    print("Grafik 'logs/learning_curve.png' olarak kaydedildi!")


if __name__ == "__main__":
    plot_learning_curves()