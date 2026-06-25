import gymnasium as gym
import numpy as np
import pickle
import sys
import os
import csv
import json

sys.path.append("./code")
from dyna_q_agent import MyDynaQAgent
from drone_dispatch_env import Config


def make_serializable(obj):
    """NumPy dizilerini JSON formatına uygun hale getiren yardımcı fonksiyon."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [make_serializable(i) for i in obj]
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    return obj


def collect_data_for_role_c_csv(num_episodes=50):
    print(f"Rol C (Dyna-Q) için CSV veri toplama işlemi başlıyor... ({num_episodes} Bölüm)")
    env = gym.make("DroneDispatch-v0")
    config = Config()

    agent = MyDynaQAgent(config, epsilon=0.1)

    try:
        with open("weights/dyna_q.pkl", "rb") as f:
            agent.q_table = pickle.load(f)
        print("Şampiyon Q-Tablosu başarıyla yüklendi!")
    except FileNotFoundError:
        print("HATA: weights/dyna_q.pkl bulunamadı. Lütfen önce ajanı eğitin.")
        return

    csv_rows = []

    for ep in range(num_episodes):
        obs, info = env.reset(seed=ep + 5000)
        done = False

        while not done:
            action = agent.act(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)

            obs_json = json.dumps(make_serializable(obs))
            next_obs_json = json.dumps(make_serializable(next_obs))

            # 5. Sütun olan 'done' verisini belirliyoruz
            is_done = bool(terminated or truncated)

            # İstenen tam 5 sütunluk yapı: S, A, R, S', Done
            csv_rows.append([
                obs_json,
                int(action),
                float(reward),
                next_obs_json,
                is_done
            ])

            obs = next_obs
            done = is_done

        if (ep + 1) % 10 == 0:
            print(f"Kayıt: {ep + 1}/{num_episodes} bölüm tamamlandı.")

    print("\nVeriler toparlanıyor, CSV dosyasına yazılıyor...")

    csv_file_path = "role_c_dataset.csv"
    with open(csv_file_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        # Sadece istediğin 5 başlık eklendi
        writer.writerow(["observations", "actions", "rewards", "next_observations", "done"])

        writer.writerows(csv_rows)

    print(f"Başarılı! Toplam {len(csv_rows)} satır kaydedildi.")
    print(f"Dosya ana dizine '{csv_file_path}' adıyla çıkarıldı.")


if __name__ == "__main__":
    collect_data_for_role_c_csv()