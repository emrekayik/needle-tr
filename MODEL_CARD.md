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

## v1.1.0

Bu sürüm Python paketini, veri üretimini ve değerlendirme yöntemini günceller. Model ağırlıkları değişmedi. [GitHub sürümü](https://github.com/emrekayik/needle-tr/releases/tag/v1.1.0) ve [eğitim rehberi](https://github.com/emrekayik/needle-tr/blob/v1.1.0/FINETUNE_GUIDE.md) üzerinden ayrıntılara ulaşabilirsiniz.

```bash
pip install "needle-tr==1.1.0"
needle-tr benchmark --target model --suite --no-readme
```

```python
from needle_tr import create_agent

model = create_agent(shortcuts=False)
print(model.run("Ankara'da hava nasıl?", max_steps=0)["function_calls"])
```

## Türkçe araç çağırma değerlendirmesi

![Değerlendirme grafiği](benchmark_results.svg)

[50 sorgunun sonuçları](https://huggingface.co/emrekayik/needle-tr/blob/main/benchmarks/v1.1.0.json) modelin ilk kararını gösterir. Kural tabanlı kestirmeler kapalıdır ve araçlar çalıştırılmaz. Her araç için 10 sorgu ve araç gerektirmeyen 10 örnek vardır. Bu sorguların hiçbiri GitHub'daki `data/needle_train.jsonl` dosyasında birebir yer almıyor. Önceki 210 soru bu dosyayla çakıştığından eski puanlar bu ölçümle karşılaştırılamaz.

| Ölçüt | Son koşu |
| --- | ---: |
| Doğru araç kararı | 35/50 (%70) |
| Doğru karar ve tüm argümanların tam eşleşmesi | 15/50 (%30) |
| Ayrıştırılabilen yanıt | 47/50 (%94) |
| Gereksiz çağrıdan kaçınma | 0/10 |

İki koşuda araç doğruluğu aynı kaldı. Argümanlar ilkinde 17, ikincisinde 15 örnekte tam eşleşti. Dış boşluklar temizlenir. Fazladan anahtarlar ve kısmi metin eşleşmeleri hata sayılır. Ölçüm macOS arm64 ve cactus-needle 3.0.5 ile yapıldı. Bu küçük örneklem genel performansı belirlemek için yetersizdir.

**Kullanım sınırı** — Model, işlem istenmediğinde de araç çağrısı üretebilir. Mesaj, alarm ve hava araçları örnektir. Gerçek hizmetlerde argümanları doğrulayın ve işlem öncesinde kullanıcı onayı alın.

## Dosyalar

- `needle3-tr.cact` yerel Needle 3 modelidir (63 MB). SHA-256 değeri `2d3e8e861fae1d53ffa8b2ffc599401d0a2bf63f3d25ace4708a0c9358ec1100`.
- `checkpoints/needle_lora.safetensors` Needle 3 LoRA adaptörüdür.
- `python/needle_tr-1.1.0-py3-none-any.whl` Python paketidir.
- `data/` altındaki eski dosyalar bu sürümün değerlendirme kümesi değildir.
