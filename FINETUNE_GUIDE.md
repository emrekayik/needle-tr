# Needle-TR: Cactus Needle 3 Fine-Tuning Rehberi

Bu proje, [Cactus Compute Needle 3](https://cactuscompute.com/blog/finetuning-needle) modelini  
Türkçe araç çağırma (tool calling) görevine özel olarak fine-tune etmek için tasarlanmıştır.

---

## 🏗️ Mimari ve Çalışma Prensibi

```
1. Araçlar (tools.py)
   ├── get_weather, send_message, set_alarm, calculate
   └── Needle 3 uyumlu JSON şemaları
       │
       ▼
2. Veri Üretimi (generate-data)
   ├── Yerleşik Türkçe tohum (seed) örnekler  ← çevrimdışı, API gerekmez
   ├── Deterministic sentetik çoğaltıcı
   └── (Opsiyonel) Ollama ile ekstra varyasyon
       │
       ▼
3. Veri Kümeleri — Needle 3 formatı
   ├── data/train.jsonl  { query, tools, answers, reasoning }
   └── data/val.jsonl
       │
       ▼
4. Fine-Tuning  (needle finetune / trainer.py)
   ├── JAX / Flax tabanlı, Needle 3 base ağırlıklar üzerinde LoRA
   ├── Checkpoint: checkpoints/needle3.safetensors  (otomatik indirilir)
   └── Çıktı: models/adapter.safetensors
       │
       ▼
5. Derleme  (needle build / cmd_build)
   ├── LoRA adaptörü + taban model → .cact arşivi
   └── Çıktı: models/needle3-tr.cact   (~30–65 MB)
       │
       ▼
6. Çalıştırma
   ├── needle_tr.create_agent(weights="models/needle3-tr.cact")
   └── (Opsiyonel) Ollama Modelfile ile dağıtım
```

---

## 🚀 Adım Adım Kullanım

### 1. Veri Seti Oluşturma

Yerleşik Türkçe veri (API gerekmez):

```bash
uv run needle-tr generate-data --num-samples 120
```

Ollama üzerinden ek varyasyon üret (opsiyonel, Ollama çalışıyor olmalı):

```bash
uv run needle-tr generate-data --use-ollama --ollama-model qwen2.5:7b
```

### 2. Doğrulama (Dry-run)

Eğitim başlatmadan veri ve parametreleri kontrol et:

```bash
uv run --extra train needle-tr train --dry-run
```

### 3. Fine-Tuning

Needle 3 base ağırlıklar (121M parametre, ~29 MB) üzerinde LoRA eğitimi:

```bash
uv run --extra train needle-tr train --epochs 10
```

Hızlı bir deneme için tüm eğitim ayarlarını tek seçenekle küçültebilirsiniz:

```bash
uv run --extra train needle-tr train --quick --no-build
```

`--quick`; epoch sayısını 1'e, maksimum sekans uzunluğunu 512'ye, LoRA rank'ini
8'e ve derleme katmanı sayısını 2'ye indirir. Açıkça verdiğiniz değerler bu
profilde önceliklidir. Gerçek model çıktısı gerektiğinde `--no-build` seçeneğini
kaldırın.

Tüm parametreler:

| Parametre | Varsayılan | Açıklama |
|-----------|-----------|----------|
| `--epochs` | 10 | Epoch sayısı (küçük veri için 10–30 önerilir) |
| `--batch-size` | 16 | Batch boyutu |
| `--lr` | 1e-4 | Öğrenme oranı |
| `--lora-rank` | 16 | LoRA rank |
| `--lora-alpha` | 32.0 | LoRA alpha |
| `--max-len` | 1024 | Max token uzunluğu |
| `--layers` | 20 | Hedef katman sayısı (2–20) |
| `--checkpoint` | None | Özel base checkpoint yolu (None = otomatik) |
| `--output-dir` | models | Model kayıt dizini |

### 4. Model Derleme (.cact)

Fine-tuning sonrası **otomatik olarak** çalışır. Manuel çalıştırmak için:

```bash
uv run --extra train needle-tr build --lora models/adapter.safetensors --out models/needle3-tr.cact
```

### 5. Modeli Test Etme

```bash
uv run needle-tr run "Lagos'ta hava nasıl?"
uv run needle-tr run "Ahmet'e 'Toplantı başladı' mesajı gönder"
uv run needle-tr run "Saat 07:30'a alarm kur"
```

Python'dan:

```python
from needle_tr import create_agent

agent = create_agent(weights="models/needle3-tr.cact")
print(agent.run("25 * 4 hesapla")["results"])
```

### 6. Benchmark

```bash
uv run needle-tr benchmark --target agent
```

---

<a id="ozel-arac"></a>

## Kendi aracınızı geliştirin

Örnekte kullanıcı “Stok sorgula: Kalem” yazdığında model ürün adını çıkarır. Stok miktarını Python fonksiyonu katalogdan okur. Kendi uygulamanızda sözlüğü bir veritabanı sorgusuyla değiştirebilirsiniz. Yeni bir aracı denemek için modeli yeniden eğitmeniz gerekmez.

### 1. Fonksiyonu tek başına deneyin

[Örnek dosyada](examples/stok_sorgula.py) `stok_sorgula(urun: str)` tek bir ürün adı alır. Fonksiyonun adı araç adı, açıklaması modelin gördüğü açıklama, parametreleri de çağrının alanları olur. Varsayılan değeri olmayan parametreler zorunludur. Aynı ajandaki araçlara farklı isimler verin.

Proje kökünde aşağıdaki Python kodunu çalıştırın. İlk iki adım model ağırlığı gerektirmez.

```python
from examples.stok_sorgula import stok_sorgula

assert stok_sorgula("Kalem") == {"urun": "kalem", "adet": 12}
assert stok_sorgula("Defter") == {"urun": "defter", "adet": 0}
assert "hata" in stok_sorgula("Cetvel")
```

Stokta kalmayan ürün ile katalogda bulunmayan ürün ayrı sonuçlar döndürür. Kendi aracınızda da geçersiz girdileri ve boş sonuçları tanımlayın.

v1.3.0 ile gelen `@tool` fonksiyonu doğrudan çağrılabilir durumda tutar. Aracı yalnızca onu listeye ekleyen ajanlar kullanır. Mevcut `create_agent` çağrıları ve dekoratörsüz fonksiyonlar da desteklenir.

```python
from needle_tr import Agent, tool

@tool(name="stok_sorgula", description="Ürünün stokta kaç adet kaldığını sorgular.",
      triggers=["stok", "kaç adet"])
def stok_bul(urun: str) -> dict:
    return {"urun": urun, "adet": {"kalem": 12}.get(urun.lower())}

ajan = Agent(tools=[stok_bul])
print(ajan.schemas())
print(ajan.schemas(format="openai"))
```

`name` modelin gördüğü adı, `description` açıklamayı değiştirir. `triggers` Needle şemasına eklenir ve OpenAI biçiminde çıkarılır. Aynı ajan içinde iki araç aynı adı kullanamaz. Fonksiyonlar senkron olmalı ve parametrelerini isimle alabilmelidir.

### 2. Modelin göreceği şemayı inceleyin

```bash
uv run python examples/stok_sorgula.py --schema
```

Çıktıda `name` alanı `stok_sorgula`, `parameters.required` listesi `["urun"]` ve `urun` türü `string` olmalı. Şemayı Python içinde almak için `get_tools_schema([stok_sorgula])` kullanın.

### 3. Aracı ajana bağlayın

```python
from examples.stok_sorgula import stok_sorgula, sorgula
from needle_tr import Agent
from needle_tr.tools import ACTIVE_TOOLS

ajan = Agent(tools=[stok_sorgula])
print(ajan.schemas())
print(ajan.preview("Stok sorgula: Kalem"))
print(sorgula(ajan, "Defter stokta var mı?"))

# Yerleşik araçları da kullanmak isterseniz bu listeyi verin.
tum_araclar = [*ACTIVE_TOOLS, stok_sorgula]
karma_ajan = Agent(tools=tum_araclar)
```

`tools=` yalnızca bu ajan için geçerlidir. Hazır `needle_tr.agent` ve `needle-tr run` kendi araç listelerini kullanır. Özel liste verildiğinde yerleşik hava ve hesaplama kestirmeleri devreye girmez.

`preview()` araçları çalıştırmadan `run(..., max_steps=0)` yanıtının `function_calls` listesini döndürür. Sonraki `run()` yeni bir tahmin üretir. Beklenen çağrı aşağıdaki gibidir.

```json
[{"name":"stok_sorgula","arguments":{"urun":"Kalem"}}]
```

Normal `ajan.run(soru)` çağrısı önerilen araçları otomatik çalıştırabilir. Örnekteki `sorgula` ise yalnızca tek bir çağrı, doğru araç adı ve beklenen parametreler geldiğinde fonksiyonu çağırır. Gerçek bir sipariş veya mesaj işleminde yetkiyi uygulamada kontrol edin, işlemin ayrıntılarını kullanıcıya gösterin ve onaylanan parametrelerle çalıştırın.

### 4. Komut satırından sınayın

```bash
uv run python examples/stok_sorgula.py "Stok sorgula: Kalem"
uv run python examples/stok_sorgula.py "Defter stokta var mı?"
```

Sırasıyla 12 ve 0 beklenir. Model boş liste, birden fazla çağrı veya yanlış ürün döndürebilir. Önce `function_calls` içeriğini inceleyin. Fonksiyon adı ve açıklamasını kullanıcıların sorgularındaki terimlerle eşleştirin. Araçları birlikte kullanacaksanız testleri tam listeyle tekrarlayın.

### 5. Gerekirse özel eğitim verisi hazırlayın

`generate-data` yerleşik dört araca ait şablonları kullanır. Yeni aracınız için JSONL dosyasına her sorgunun yanında aynı araç listesinin şemasını ve beklenen çağrıyı yazın. Aşağıdaki örnek dosya biçimini denemek içindir.

```python
import json
from pathlib import Path
from examples.stok_sorgula import stok_sorgula
from needle_tr.tools import get_tools_schema

sema = get_tools_schema([stok_sorgula])
ornekler = [
    ("Silgi kaç adet kaldı?", [{"name": "stok_sorgula", "arguments": {"urun": "Silgi"}}]),
    ("Kalem kelimesini İngilizceye çevir.", []),
]
with Path("stok_ornekleri.jsonl").open("x", encoding="utf-8") as dosya:
    for soru, cevap in ornekler:
        satir = {"query": soru, "tools": sema, "answers": cevap, "reasoning": ""}
        dosya.write(json.dumps(satir, ensure_ascii=False) + "\n")
```

```bash
uv run needle-tr train --data stok_ornekleri.jsonl --dry-run
```

Negatif örnekte ürün adı geçse de kullanıcı stok sormuyor. Bu nedenle `answers` boş. Eğitimden önce farklı ürünler, ifade biçimleri ve konu dışı sorgular ekleyin. Test için ayrı sorgular saklayın. Eğitimden sonra yeni ağırlıkları `uv run python examples/stok_sorgula.py --weights models/needle3-tr.cact` ile deneyin.

---

## 🦙 Ollama Entegrasyonu (Opsiyonel)

Needle 3 modeli Ollama gerektirmez. Ancak Ollama tabanlı dağıtım istiyorsanız:

```bash
# Modelfile oluştur
uv run needle-tr export-ollama --base-model qwen2.5:7b --model-name needle-tr

# Ollama'ya kaydet
ollama create needle-tr -f Modelfile
ollama run needle-tr "25 * 4 hesapla"
```

---

## 📊 Veri Formatı (Needle 3)

Her satır tek bir JSON nesnesi:

```json
{
  "query": "İstanbul için hava durumu nedir?",
  "tools": [{ "name": "get_weather", "description": "...", "parameters": {...} }],
  "answers": [{ "name": "get_weather", "arguments": { "city": "İstanbul" } }],
  "reasoning": "'İstanbul' -> city"
}
```

**Önemli kurallar:**
- `reasoning`: Sorgu içindeki değer → argüman eşlemesini açıklar (parametre grounding)
- Negatif örnekler (`answers: []`): ~1/8 oranında olmalı (model her şeye araç çağırmasın)
- `tools`: Her satıra tam şema eklenir

---

## 🔧 Platform Fine-Tuning (Cactus GPU)

Cactus Platform'da GPU ile eğitmek için (API anahtarı gerekir):

```bash
uv run needle-tr platform finetune data/train.jsonl
```

Daha fazla bilgi: [cactuscompute.com](https://cactuscompute.com)
