# Needle-TR v1.3.0 · 15 Aralık 2026

PyPI'dan kurulan `needle-tr==1.3.0` ile `cactus-needle==3.0.5`, Python 3.12.12, macOS arm64. Model dosyaları v1.2.0 ve lite-v1.2.0 sürümlerinden alındı. Çalıştırıcı dosyaları boyut ve SHA-256 ile doğrular.

## Tur başına sonuçlar

| Ağırlık ve kip | 90 soruda doğru karar | 90 soruda tam eşleşme | 20 komutta doğru karar | 20 komutta tam eşleşme | 4 olumsuz komutta doğru karar |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standart model | 69 | 65 | 7 | 1 | 1 |
| Standart ajan | 69 | 65 | 14 | 13 | 1 |
| Lite model | 70 | 66 | 8 | 2 | 2 |
| Lite ajan | 70 | 66 | 15 | 14 | 2 |

Üç turda sayılar aynı kaldı. Toplam 1.320 yanıtın tümü ayrıştırılabildi. 90 soruluk sette işlem gerektirmeyen 18 sorgunun 9’unda her yapılandırma doğru karar verdi. Özel Türkçe komutlarda kurallar tam eşleşmeyi iki modelde de 12 örnek artırdı. Bu artışın kaynağı yazılım kurallarıdır. Ağırlıklar değişmedi.

## Yöntem

- **Model** ilk kararı Türkçe kestirmeler kapalıyken üretir. **Ajan** aynı ağırlıkları varsayılan Türkçe komut kurallarıyla kullanır. Her iki kipte de `max_steps=0` kullanıldı. Ölçülen çıktı araç çağrısı önerisidir. Gerçek araçlar çalıştırılmadı.
- **90 soruluk referans** [50 yerleşik](../../src/needle_tr/evaluation.py) ve [40 ek](../generalization.jsonl) sorgudan oluşur. Her araç için 18 örnek ve araç gerektirmeyen 18 sorgu vardır. Bu sorular önceki model seçiminde kullanıldı.
- **20 Türkçe komut** [ayrı bir özellik testidir](turkish.jsonl). Sekiz alarm, sekiz matematik ve dört işlem gerektirmeyen örnek içerir. Yazılı sayılar, Türkçe karaktersiz girişler, ekler ve olumsuz ifadeler özellikle seçildi. Hiçbiri Standart modelin 240 eğitim sorgusuyla birebir eşleşmiyor. Bu küçük set genel kullanım dağılımını temsil etmez.
- Her yapılandırma ayrı süreçte, bir ısınma sorgusundan sonra, aynı sırada üç kez çalıştırıldı. Her iki setteki sonuçlar ayrı tutuldu. Üç tekrar aynı girdileri kullandığından bağımsız soru sayısını artırmaz.
- **Doğru karar** beklenen araç adını veya doğru biçimde çağrı yapılmamasını gerektirir. **Tam eşleşme** ayrıca tüm parametrelerin aynı olmasını gerektirir. Baş ve son boşlukları temizlenir. Eşdeğer matematik ifadelerinin farklı yazılışları da hata sayılır. “Yarın” bilgisi simülasyonun etiket alanında beklenir.
- **Gecikme** yalnızca `agent.run` çağrısını kapsar. Ajan kural ile yanıt verirse süreye o yol dahil edilir. Model yükleme, indirme, puanlama ve araç yürütme hariçtir. Medyan ve 95. yüzdelik dilim (P95) her setin üç turdaki süreleri birleştirilerek hesaplanır. Ölçümler cihaza ve sistem yüküne bağlıdır.

## Sorgu düzeyinde veriler

| Ağırlık | Model | Ajan |
| --- | --- | --- |
| Standart | [JSON](standard-model.json) | [JSON](standard-agent.json) |
| Lite | [JSON](lite-model.json) | [JSON](lite-agent.json) |

Her JSON dosyası iki setin sorularını, beklenen çağrıları, tur ve soru numarasına göre tahminleri, süreleri ve özetleri içerir. Soru numaraları 1'den başlar.

## Yeniden çalıştırma

Depo kökünde, Python 3.12 ile oluşturulmuş temiz bir sanal ortamda çalıştırın. Çıktılar varsayılan olarak `scratch/benchmark/` dizinine yazılır.

```bash
python -m pip install needle-tr==1.3.0
needle-tr models pull standard
needle-tr models pull lite
for name in standard lite; do
  weights=$(python -c 'import sys; from needle_tr.models import require_model; print(require_model(sys.argv[1]))' "$name")
  for mode in model agent; do
    python scripts/benchmark_release.py "$name" "$mode" "$weights"
  done
done
```
