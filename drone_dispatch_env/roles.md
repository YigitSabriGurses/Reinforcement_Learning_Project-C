# Proje Görev Dağılımı ve Roller

Bu proje kapsamında Reinforcement Learning yöntemlerinin uygulanması amacıyla aşağıdaki görev dağılımı yapılmıştır:

| Rol | Sorumlu Kişi | Odaklanılan Yöntemler |
| :--- | :--- | :--- |
| **A (Value-based)** | Ömer Faruk Kul | DQN, Double DQN, Dueling DQN |
| **B (Policy-based)** | Yiğit Sabri Gürses | REINFORCE, GAE, A2C, DDPG |
| **C (Planning)** | Enes Kağan Yılmaz | Dyna-Q, MCTS / Rollout Repositioning |

*Not: Tüm ekip üyeleri, sorumlu oldukları algoritmaların `Codes/` dizinindeki implementasyonlarından ve ilgili `weights/` dosyalarının güncelliğinden sorumludur.*

## Ortak Takım Bileşenleri

Proje yönergelerinde belirtilen ortak takım görevleri ekip üyeleri arasında aşağıdaki şekilde paylaşılmıştır:

### Offline Reinforcement Learning (Takım Çalışması)

- **Yiğit Sabri Gürses:** Offline RL aşamasında kullanılmak üzere çevrim içi eğitimlerden elde edilen deneyim kayıtlarını (state, action, reward, next state geçişleri) toplayarak ortak veri setini oluşturmuştur.
- **Ömer Faruk Kul:** Oluşturulan veri seti üzerinde Offline RL deneylerini çalıştırmış, eğitim süreçlerini yürütmüş ve performans sonuçlarını elde etmiştir.
- **Enes Kağan Yılmaz:** Offline RL deneylerinin sonuçlarını analiz etmiş, bulguları yorumlamış ve raporlama ile dokümantasyon çalışmalarını hazırlamıştır.

Bu çalışmalar ekip tarafından ortak değerlendirilmiş ve nihai sonuçlar proje raporuna birlikte entegre edilmiştir.