import pickle
import sys

# 'code' klasörünü Python'un modül arama yoluna ekliyoruz
sys.path.append("./code")

from drone_dispatch_env import Config, evaluate, GreedyNearest
from dyna_q_agent import MyDynaQAgent  # Artık klasör adını yazmadan doğrudan çekebiliriz


def main():
    print("Modeller yükleniyor ve test ortamı hazırlanıyor...")
    config = Config()

    # 1. Kendi Ajanımızı Yükleyelim
    # DİKKAT: Artık test aşamasındayız, bu yüzden epsilon=0.0 vererek
    # rastgele keşfetmeyi kapatıyoruz. Sadece bildiği en iyi hamleleri yapacak!
    my_agent = MyDynaQAgent(config, epsilon=0.0)

    try:
        with open("weights/dyna_q.pkl", "rb") as f:
            my_agent.q_table = pickle.load(f)
        print("Dyna-Q ağırlıkları başarıyla yüklendi!")
    except FileNotFoundError:
        print("HATA: weights/dyna_q.pkl bulunamadı. Lütfen önce ajanı eğitin.")
        return

    # 2. Rakip Ajanı (Baseline) Yükleyelim
    baseline_agent = GreedyNearest(config)

    # 3. Yönergeye Göre Test İşlemi (En az 3 farklı tohum/seed)
    test_seeds = [0, 1, 2]
    print(f"\nDeğerlendirme başlatılıyor... (Kullanılan Seed'ler: {test_seeds})")

    my_results = evaluate(my_agent, config, seeds=test_seeds)
    baseline_results = evaluate(baseline_agent, config, seeds=test_seeds)

    # 4. Sonuçları Karşılaştırmalı Tablo Olarak Yazdır
    print("\n" + "=" * 60)
    print(f"{'METRİK':<20} | {'SENİN DYNA-Q':<15} | {'GREEDY NEAREST':<15}")
    print("-" * 60)

    # Kıyaslayacağımız temel metrikler
    metrics = ["cost_per_order", "success_rate", "energy_per_order", "depletion_events"]

    for m in metrics:
        my_val = my_results['mean'][m]
        base_val = baseline_results['mean'][m]
        print(f"{m:<20} | {my_val:<15.4f} | {base_val:<15.4f}")

    print("=" * 60)
    print("\n* Not: cost_per_order (sipariş başı maliyet) değerinin rakibinden DÜŞÜK olması hedeflenmektedir.")


if __name__ == "__main__":
    main()