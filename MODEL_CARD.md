---
language:
  - tr
  - en
license: apache-2.0
library_name: cactus-needle
pipeline_tag: text-generation
tags:
  - needle
  - needle3
  - tool-calling
  - function-calling
  - on-device
  - edge
  - quantization
  - turkish
  - agent
base_model: Cactus-Compute/needle3
---

# 🇹🇷 Needle-TR: Türkçe On-Device Temel Model (Needle 3 Tabanlı)

> **Needle-TR**, harici LLM'lere (Qwen, Llama vb.) ihtiyaç duymadan, doğrudan **[Cactus Needle 3](https://huggingface.co/Cactus-Compute/needle3)** mimarisi üzerine inşa edilmiş ve Türkçe fonksiyon çağırma (**Tool Calling**) için yerel olarak fine-tune edilmiş orijinal **Needle** modelidir.

## Needle-TR v1.3.0

- Türkçe saat, yüzde ve dört işlem komutlarını yazıyla veya Türkçe karakter kullanmadan girebilirsiniz.
- `@tool` ile tanımladığınız fonksiyonları `Agent` üzerinden kullanabilir, `preview()` ile önerilen çağrıları çalıştırmadan görebilirsiniz.
- `models` komutuyla Standart ve Lite modellerini indirebilir, doğrulayabilir ve seçebilirsiniz.
- `init`, `add-tool`, `chat`, `doctor` ve `version` komutları eklendi.

```bash
python -m pip install --upgrade "needle-tr==1.3.0"
needle-tr doctor
needle-tr models list
needle-tr chat --preview
```

Standart ve Lite ağırlıkları aynı kaldı. Her sohbet satırı bağımsız işlenir. Alarm, mesaj ve hava durumu araçları simülasyondur.

[Özel araç rehberi](https://github.com/emrekayik/needle-tr/blob/v1.3.0/FINETUNE_GUIDE.md#ozel-arac) · [Model dosyaları](https://huggingface.co/emrekayik/needle-tr/tree/v1.3.0)

## Needle-TR Lite v1.2.0

Needle-TR Lite, v1.2.0 ağırlıklarından üretilen 19 katmanlı bir modeldir. Boyutu 54,5 MB ile standart modelden %14,1 daha küçüktür. Standart model varsayılan olarak kalır.

[Lite modelini indir](https://huggingface.co/emrekayik/needle-tr/resolve/lite-v1.2.0/needle3-tr-lite.cact) · [Karşılaştırma raporu](https://github.com/emrekayik/needle-tr/blob/lite-v1.2.0/benchmarks/LITE.md) · [Sorgu bazında sonuçlar](https://github.com/emrekayik/needle-tr/blob/lite-v1.2.0/benchmarks/lite-v1.2.0.json)

Model seçiminde kullanılan 90 sorguda iki ölçümde de 65 tam eşleşme (%72,2) elde edildi. Özel stok aracı dört denemede doğru çağrıldı. Gerçek işlemlerden önce araç ve parametreleri doğrulayın.

```bash
pip install "needle-tr==1.3.0"
```

```python
from huggingface_hub import hf_hub_download
from needle_tr import create_agent

weights = hf_hub_download("emrekayik/needle-tr", "needle3-tr-lite.cact", revision="lite-v1.2.0")
model = create_agent(weights=weights, shortcuts=False)
print(model.run("391 + 68 kaç eder?", max_steps=0)["function_calls"])
```

SHA-256 `4a47946e2278649bb6e74a434e688e08b93fa09cdbae74710a514eaf95e61aad`

## Standart model v1.2.0

Bu sürüm 240 Türkçe örnekle eğitilen yeni Needle 3 ağırlıklarını, LoRA adaptörünü ve [özel araç geliştirme rehberini](https://github.com/emrekayik/needle-tr/blob/v1.3.0/FINETUNE_GUIDE.md#ozel-arac) içerir.

```bash
pip install "needle-tr==1.3.0"
```

Eski bir yerel model varsa aşağıdaki kod sürümü açıkça seçer.

```python
from huggingface_hub import hf_hub_download
from needle_tr import create_agent

weights = hf_hub_download("emrekayik/needle-tr", "needle3-tr.cact", revision="v1.2.0")
model = create_agent(weights=weights, shortcuts=False)
print(model.run("391 + 68 kaç eder?", max_steps=0)["function_calls"])
```

## Değerlendirme

![Sonuçlar](benchmark_results.svg)

| Sorgular | Doğru araç kararı | Argümanlar dahil tam eşleşme |
| --- | ---: | ---: |
| Yerleşik 50 soru | 40/50 | 39/50 |
| Ek 40 soru | 28/40 | 25/40 |
| Toplam | 68/90 (%75,6) | 64/90 (%71,1) |

Her iki modelde ilk tahmini kestirmeleri kapatarak ölçtük. Başarılı boş çağrı listesi, işlem gerekmeyen sorgularda doğru sayıldı. Sorgular eğitim verisiyle birebir çakışmıyor ancak model seçiminde kullanıldı. [Deney notları](https://github.com/emrekayik/needle-tr/blob/v1.2.0/benchmarks/TRAINING.md) ve [tahminler](https://huggingface.co/emrekayik/needle-tr/blob/v1.2.0/benchmarks/tr-v3.json) ayrıntıları içerir.

**Sınırlamalar** — Hava durumu aracı seçimi 14/18’den 11/18’e geriledi. Araç gerektirmeyen 18 sorgunun 9’unda model yanlış karar verdi. Mesaj, alarm ve hava araçları örnektir. Gerçek işlemlerde parametreleri doğrulayın ve kullanıcı onayı alın.

## Dosyalar

- `needle3-tr.cact` yerel modeldir. SHA-256 değeri `9029186908d0272be018964d898efcbd8fb7e6ef341ad6ffc01028eaad169806`.
- `checkpoints/needle_lora.safetensors` bu sürümün Needle 3 adaptörüdür.
- `data/v1.2.0/train.jsonl` eğitimde kullanılan 240 örneği içerir. Diğer veri dosyaları eski sürümlere aittir.
- `python/needle_tr-1.3.0-py3-none-any.whl` kurulabilir Python paketidir.
- [Stok sorgulama örneği](https://github.com/emrekayik/needle-tr/blob/v1.3.0/examples/stok_sorgula.py) özel fonksiyon kaydını ve çağrı doğrulamayı gösterir.
