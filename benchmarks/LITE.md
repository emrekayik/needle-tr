# Needle-TR Lite v1.2.0

Needle-TR Lite, v1.2.0 ağırlıklarından üretilen 19 katmanlı bir modeldir. Boyutu 54,5 MB ile standart modelden %14,1 daha küçüktür. Standart model varsayılan olarak kalır.

[Lite modelini indir](https://huggingface.co/emrekayik/needle-tr/resolve/lite-v1.2.0/needle3-tr-lite.cact) · [GitHub sürümü](https://github.com/emrekayik/needle-tr/releases/tag/lite-v1.2.0) · [Sorgu bazında sonuçlar](https://github.com/emrekayik/needle-tr/blob/lite-v1.2.0/benchmarks/lite-v1.2.0.json)

Model seçiminde kullanılan 90 sorguda iki ölçümde de 65 tam eşleşme (%72,2) elde edildi. Özel stok aracı dört denemede doğru çağrıldı. Gerçek işlemlerden önce araç ve parametreleri doğrulayın.

```bash
pip install "needle-tr==1.2.0"
```

```python
from huggingface_hub import hf_hub_download
from needle_tr import create_agent

weights = hf_hub_download("emrekayik/needle-tr", "needle3-tr-lite.cact", revision="lite-v1.2.0")
model = create_agent(weights=weights, shortcuts=False)
print(model.run("391 + 68 kaç eder?", max_steps=0)["function_calls"])
```

SHA-256 `4a47946e2278649bb6e74a434e688e08b93fa09cdbae74710a514eaf95e61aad`

## Katman karşılaştırması

v1.2.0 adaptörünü yeniden eğitmeden, farklı katman seçimleriyle yerel W4A8 arşivleri oluşturduk. Her adayda aynı 50 yerleşik ve 40 ek sorguyu, kural tabanlı kestirmeler olmadan ölçtük. Tabloda doğru karar ve argümanların birlikte tam eşleştiği sorgu sayıları yer alıyor. Boyutlar ondalık MB cinsindendir.

| Katman seçimi | MB | Tam eşleşme / 90 | Özel stok aracı / 4 |
| --- | ---: | ---: | ---: |
| 20 katman (v1.2.0) | 63,44 | 64 ve 65 | 4 |
| 19 katman (standart) | 62,41 | 62 | 4 |
| 19 katman (15. indeks çıkarıldı) | 54,50 | 65 ve 65 | 4 |
| 18 katman | 53,47 | 67 ve 67 | 2 |
| 17 katman | 52,45 | 52 | 3 |
| 16 katman | 51,42 | 52 | 2 |

Özel araç denemesinde yalnızca `stok_sorgula` kayıtlıydı. Dört girdi “Stok sorgula: Kalem”, “Defter stokta var mı?”, “Silgi stokta var mı?” ve “stok_sorgula urun=kalem” idi. Bu sorgular ve 90 soruluk set aday seçiminde kullanıldı. Sonuçlar diğer özel araçlar için başarı garantisi vermez.

## Yerel üretim

Eğitim bağımlılıkları, v1.2.0 adaptörü, taban checkpoint ve tokenizer içeren Needle 3 arşivi gerekir. Dışa aktarma mevcut bir çıktı dosyasının üzerine yazmaz.

```bash
mkdir -p models/lite
.venv/bin/python scripts/export_local_adapter.py --adapter models/tr-v3/adapter.safetensors --drop-layer 15 --output models/lite/needle3-tr-lite.cact
.venv/bin/python scripts/evaluate_weights.py models/lite/needle3-tr-lite.cact models/lite/results.json
.venv/bin/python examples/stok_sorgula.py --weights models/lite/needle3-tr-lite.cact
```

Standart seçim için `--drop-layer 15` yerine `--layers 18` kullanıp farklı bir çıktı yolu verin.
