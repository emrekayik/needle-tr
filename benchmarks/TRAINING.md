# Türkçe araç çağırma deneyleri

13 Aralık 2026 tarihinde aynı Needle 3 tabanından iki ayrı LoRA adaptörü eğitildi. Yerel varsayılan olarak ikinci aday seçildi. Önceki ağırlıklar projenin kökündeki `needle3-tr.cact` dosyasında kaldı. `NEEDLE_TR_WEIGHTS` değişkeni tanımlıysa yerel varsayılandan önce gelir.

## Sonuçlar

Her hücrede ilk sayı doğru araç kararı, ikinci sayı doğru karar ve tam parametre eşleşmesidir. Gereksiz işlemden kaçınmak her iki ölçüte dahildir.

| Ağırlık | Mevcut 50 sorgu | Ek 40 sorgu | Toplam 90 sorgu | Araç gerektirmeyen 18 sorguda doğru karar |
| --- | ---: | ---: | ---: | ---: |
| [v1.1.0](old.json) | 35 / 16 | 22 / 6 | 57 / 22 | 0 |
| [İlk aday](tr-v2.json) | 37 / 25 | 25 / 15 | 62 / 40 | 0 |
| [İkinci aday](tr-v3.json) | 40 / 39 | 28 / 25 | 68 / 64 | 9 |

| Kategori | Eski doğru karar | Yeni doğru karar | Eski tam eşleşme | Yeni tam eşleşme |
| --- | ---: | ---: | ---: | ---: |
| Hava durumu | 14 | 11 | 8 | 9 |
| Mesaj | 8 | 12 | 4 | 12 |
| Alarm | 17 | 18 | 2 | 16 |
| Hesaplama | 18 | 18 | 8 | 18 |
| Araç gerekmiyor | 0 | 9 | 0 | 9 |

Her kategoride 18 soru var. Hava durumu için doğru araç seçimi geriledi. Model bazı şehir sorgularında işlem yapmıyor. Özellikle etiketli alarmlar ve işlem yapılmaması istenen komutlarda hatalar sürüyor. Gerçek işlemlerden önce kullanıcı onayı alın.

### Yöntem

- Eğitim için 240 tek turlu sentetik sorgu kullanıldı. Her grupta 48 örnek vardı. İlk aday yalnızca çağrı hedefiyle eğitildi. İkinci aday parametre kaynaklarını veya araç gerekmediğini belirten kısa açıklamalar da kullandı. Eğitim ayarları da değiştiği için fark tek bir nedene bağlanamaz.
- Mevcut 50 sorudaki hatalar veri tasarımına yön verdi. [Ek 40 soru](generalization.jsonl) ilk adayın eğitimi başladıktan sonra yazıldı. Her iki set de model seçiminde kullanıldı. Eğitimle birebir metin çakışması yok. Sonuçlar bağımsız bir üretim performansı tahmini olarak yorumlanmamalı.
- macOS arm64 üzerinde cactus-needle 3.0.5, CPU ve W4A8 çıktı kullanıldı. Modelin ilk tahmini ölçüldü. Kestirmeler kapalıydı ve araçlar çalıştırılmadı. Başarılı ve açıkça boş çağrı listesi geçerli bir araç çağırmama kararı sayıldı. Eksik liste veya yürütme hatası başarı sayılmadı. Tüm ağırlıklar aynı kodla tekrar ölçüldü. Çalışma zamanı tarih bilgisi içerdiğinden tek koşu sonuçları değişebilir.
- İkinci adayda 240 örnekten birinin son iki bitiş belirteci 264 uzunluk sınırı nedeniyle kesildi. Çağrının adı, alıcısı ve metni tam kaldı. Tekrar eğitimde bu kesintiyi önlemek için sınır 272 yapılabilir.

## Tekrar çalıştırma

Proje kökünde eski model arşivi ve `checkpoints/needle3.safetensors` taban dosyası gerekir. Eğitim ve ölçüm komutlarını mevcut çıktıları korumak için ayrı bir proje kopyasında çalıştırın. Yerel dışa aktarma, eski arşivden yalnızca tokenizer verisini okur.

```bash
uv sync --locked --extra train --extra dev
.venv/bin/python scripts/turkish_curriculum.py --plain
.venv/bin/python scripts/turkish_curriculum.py
.venv/bin/needle-tr train --data models/tr-v2/train.jsonl --output-dir models/tr-v2 --epochs 4 --batch-size 8 --max-len 240 --val-split 0 --lr 0.0005 --no-build
.venv/bin/needle-tr train --data models/tr-v3/train.jsonl --output-dir models/tr-v3 --epochs 2 --batch-size 4 --max-len 264 --val-split 0 --lr 0.0007 --no-build
.venv/bin/python scripts/evaluate_weights.py needle3-tr.cact benchmarks/old.json
for variant in tr-v2 tr-v3; do
  .venv/bin/python scripts/export_local_adapter.py --adapter models/$variant/adapter.safetensors --output models/$variant/needle3-tr.cact
  .venv/bin/python scripts/evaluate_weights.py models/$variant/needle3-tr.cact benchmarks/$variant.json
done
```
