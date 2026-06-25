import numpy as np


def inspect_npz_file(file_path="role_c_dataset.npz"):
    print(f"'{file_path}' dosyası inceleniyor...\n")

    # allow_pickle=True parametresi, iç içe geçmiş sözlük (dict) gibi
    # karmaşık verileri (observations) okuyabilmemiz için şarttır.
    data = np.load(file_path, allow_pickle=True)

    # 1. Dosyanın içinde hangi bölümler (keys) var?
    print("Veri Setindeki Anahtarlar (Keys):")
    print(data.files)
    print("-" * 50)

    # 2. Her bir verinin boyutuna (shape) bakalım
    print("Veri Boyutları (Kaç adım kaydedilmiş?):")
    for key in data.files:
        array_data = data[key]
        print(f"{key:<20} | Boyut: {array_data.shape} | Veri Tipi: {array_data.dtype}")
    print("-" * 50)

    # 3. İçinden birkaç örnek satır okuyalım
    print("ÖRNEK VERİLER (İlk 5 Adım):")
    print("Aksiyonlar (Actions):", data["actions"][:5])
    print("Ödüller (Rewards):   ", data["rewards"][:5])
    print("Terminals:           ", data["terminals"][:5])

    # Gözlem verisi (observation) çok büyük olduğu için sadece ilk adımın
    # drone ve sipariş sayılarına bakalım
    ilk_gozlem = data["observations"][0]
    print("\nİlk Adımdaki Gözlem (Observation) İçeriği:")
    if isinstance(ilk_gozlem, dict):
        print(f" - Drone Sayısı: {len(ilk_gozlem.get('drones', []))}")
        print(f" - Sipariş Sayısı: {len(ilk_gozlem.get('orders', []))}")


if __name__ == "__main__":
    inspect_npz_file()