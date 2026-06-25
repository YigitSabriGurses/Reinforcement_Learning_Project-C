import gymnasium as gym
import drone_dispatch_env
import numpy as np
import random
import os
import pickle
import csv
from drone_dispatch_env import Config


class MyDynaQAgent:
    def __init__(self, config: Config, alpha=0.1, gamma=0.95, epsilon=0.1, n_planning_steps=10):
        self.config = config
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.n_planning_steps = n_planning_steps

        self.q_table = {}
        self.model = {}

    def _extract_action_context(self, obs, action):
        """Aksiyonun türüne göre bağlam (context) çıkarır."""
        N = len(obs["drones"])
        K_max = len(obs["orders"])

        if action < N * K_max:
            drone_idx = action // K_max
            order_idx = action % K_max
            drone = obs["drones"][drone_idx]
            order = obs["orders"][order_idx]

            soc = drone[2]
            bat_level = 0 if soc < 0.20 else (1 if soc < 0.60 else 2)

            dist = abs(drone[0] - order[0]) + abs(drone[1] - order[1])
            dist_level = 1 if dist < 5 else (2 if dist < 12 else 3)

            age = order[4]
            urgency = 0 if age < 20 else (1 if age < 45 else 2)

            return ("assign", bat_level, dist_level, urgency)

        elif action < N * K_max + N:
            drone_idx = action - (N * K_max)
            drone = obs["drones"][drone_idx]
            soc = drone[2]
            bat_level = 0 if soc < 0.20 else (1 if soc < 0.60 else 2)
            return ("charge", bat_level, 0, 0)

        else:
            return ("noop", 0, 0, 0)

    def _get_filtered_actions(self, obs):
        """
        HOCANIN BASELINE MANTIĞI: Tüm atama aksiyonlarını değerlendirip,
        sadece Manhattan mesafesi en kısa olanı (greedy_nearest) seçeneklerde tutar.
        Şarj ve No-op seçeneklerine dokunmaz.
        """
        valid_actions_mask = obs["action_mask"]
        valid_actions = np.where(valid_actions_mask == 1)[0]

        if len(valid_actions) == 0:
            return []

        N = len(obs["drones"])
        K_max = len(obs["orders"])

        best_assign_action = None
        min_dist = float('inf')
        filtered_actions = []

        for a in valid_actions:
            if a < N * K_max:  # Eğer bu bir atama (assignment) işlemiyse
                drone_idx = a // K_max
                order_idx = a % K_max
                drone = obs["drones"][drone_idx]
                order = obs["orders"][order_idx]

                # Manhattan mesafesi hesaplama
                dist = abs(drone[0] - order[0]) + abs(drone[1] - order[1])
                if dist < min_dist:
                    min_dist = dist
                    best_assign_action = a
            else:
                # Şarj veya No-op ise doğrudan listeye ekle
                filtered_actions.append(a)

        # En kısa mesafeli atamayı da karar listemize ekliyoruz
        if best_assign_action is not None:
            filtered_actions.append(best_assign_action)

        return filtered_actions

    def act(self, obs):
        # Milyarlarca aksiyon yerine filtrelenmiş 3-4 mantıklı aksiyonu alıyoruz
        filtered_actions = self._get_filtered_actions(obs)

        if not filtered_actions:
            return 0

        if random.random() < self.epsilon:
            return random.choice(filtered_actions)
        else:
            q_values = []
            for a in filtered_actions:
                context = self._extract_action_context(obs, a)
                q_values.append(self.q_table.get(context, 0.0))

            max_q = max(q_values)
            best_actions = [a for a, q in zip(filtered_actions, q_values) if q == max_q]
            return random.choice(best_actions)

    def update(self, obs, action, reward, next_obs, done):
        current_context = self._extract_action_context(obs, action)

        # Gelecekteki en iyi durumu hesaplarken de AYNI FİLTREYİ kullanıyoruz
        next_filtered_actions = self._get_filtered_actions(next_obs)

        if not next_filtered_actions or done:
            best_next_q = 0.0
            next_context_sample = ("noop", 0, 0, 0)
        else:
            next_q_values = []
            next_contexts = []
            for a_next in next_filtered_actions:
                nxt_ctx = self._extract_action_context(next_obs, a_next)
                next_q_values.append(self.q_table.get(nxt_ctx, 0.0))
                next_contexts.append(nxt_ctx)

            best_next_q = max(next_q_values)
            max_idx = next_q_values.index(best_next_q)
            next_context_sample = next_contexts[max_idx]

        old_q = self.q_table.get(current_context, 0.0)
        self.q_table[current_context] = old_q + self.alpha * (reward + self.gamma * best_next_q - old_q)

        self.model[current_context] = (reward, next_context_sample)

        for _ in range(self.n_planning_steps):
            if not self.model: break
            sim_context = random.choice(list(self.model.keys()))
            sim_reward, sim_next_context = self.model[sim_context]
            sim_old_q = self.q_table.get(sim_context, 0.0)
            sim_next_q = self.q_table.get(sim_next_context, 0.0)
            self.q_table[sim_context] = sim_old_q + self.alpha * (sim_reward + self.gamma * sim_next_q - sim_old_q)


if __name__ == "__main__":
    os.makedirs("weights", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # Yönergenin istediği 3 farklı seed
    training_seeds = [42, 1337, 2026]
    num_episodes = 1500

    print("3 Farklı Seed ile Eğitim ve Loglama Başlıyor...")

    for seed in training_seeds:
        print(f"\n--- Tohum (Seed) {seed} Eğitimi Başlıyor ---")
        random.seed(seed)
        np.random.seed(seed)

        env = gym.make("DroneDispatch-v0")
        agent = MyDynaQAgent(Config(), epsilon=1.0)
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

            if (ep + 1) % 500 == 0:
                print(f"Seed {seed} | Bölüm: {ep + 1}/{num_episodes} | Son Ödül: {total_reward:.2f}")

        # Her seed için ağırlıkları ve logları ayrı kaydediyoruz
        with open(f"weights/dyna_q_seed{seed}.pkl", "wb") as f:
            pickle.dump(agent.q_table, f)
        with open(f"logs/dyna_q_seed{seed}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["episode", "reward"])
            writer.writerows(log_data)

    print("\nTüm eğitimler bitti! Loglar ve ağırlıklar kaydedildi.")