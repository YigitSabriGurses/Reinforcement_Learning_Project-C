import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_ablation_curves():
    n_values = [0, 5, 10]
    colors = {0: 'red', 5: 'orange', 10: 'green'}
    labels = {0: 'n=0 (Saf Q-Learning)', 5: 'n=5 (Dyna-Q)', 10: 'n=10 (Dyna-Q)'}

    plt.figure(figsize=(10, 6))

    for n in n_values:
        file_path = f"logs/ablation_n{n}.csv"
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            # Eğrilerin okunabilir olması için 50 bölümlük hareketli ortalama (moving average) alıyoruz
            smoothed = df['reward'].rolling(window=50, min_periods=1).mean()
            plt.plot(df['episode'], smoothed, color=colors[n], label=labels[n], linewidth=2)

    plt.title("Ablation Study: Dyna-Q Planning Steps (n) Sweep")
    plt.xlabel("Episodes")
    plt.ylabel("Reward (Moving Average)")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()

    save_path = "logs/ablation_curve.png"
    plt.savefig(save_path)
    print(f"Ablasyon grafiği başarıyla kaydedildi: '{save_path}'")

if __name__ == "__main__":
    plot_ablation_curves()