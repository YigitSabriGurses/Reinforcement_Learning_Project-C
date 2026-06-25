import gymnasium as gym
import numpy as np
import random
import os
import csv
import sys

# code klasörünü Python'un bulabilmesi için yola ekliyoruz
sys.path.append("./code")
from dyna_q_agent import MyDynaQAgent
from drone_dispatch_env import Config


def run_ablation():
    os.makedirs("logs", exist_ok=True)

    # Ablasyon testi için deneyeceğimiz n değerleri (0: Saf Q-Learning, 5 ve 10: Dyna-Q)
    n_values = [0, 5, 10]
    seed = 42  # Karşılaştırmanın adil olması için tek bir sabit tohum kullanıyoruz
    num_episodes = 1500

    print("Ablasyon (Ablation) Çalışması Başlıyor...")

    for n in n_values:
        print(f"\n--- Planlama Adımı (n={n}) Eğitimi Başlıyor ---")
        random.seed(seed)
        np.random.seed(seed)

        env = gym.make("DroneDispatch-v0")

        # Ajanı ana dosyamızdan çekip, sadece bu testlik n değerini değiştirerek başlatıyoruz
        agent = MyDynaQAgent(Config(), epsilon=1.0, n_planning_steps=n)
        epsilon_min = 0.01
        epsilon_decay = 0.997
        log_data = []

        for ep in range(num_episodes):
            obs, info = env.reset(seed=ep + seed)
            done = False
            total_reward = 0

            while not done:
                action = agent.act(obs)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                agent.update(obs, action, reward, next_obs, done)
                obs = next_obs
                total_reward += reward

            agent.epsilon = max(epsilon_min, agent.epsilon * epsilon_decay)
            log_data.append([ep, total_reward])

            # İlerlemeyi görmek için
            if (ep + 1) % 500 == 0:
                print(f"n={n} | Bölüm: {ep + 1}/{num_episodes} | Son Ödül: {total_reward:.2f}")

        # Dikkat: weights (ağırlıklar) klasörüne DOKUNMUYORUZ!
        # Sadece grafik çizebilmek için eğitim geçmişini logs klasörüne kaydediyoruz.
        with open(f"logs/ablation_n{n}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["episode", "reward"])
            writer.writerows(log_data)

    print("\nAblasyon eğitimleri bitti! Loglar 'logs/' klasörüne kaydedildi.")


if __name__ == "__main__":
    run_ablation()