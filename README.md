# needle-tr

<p align="center">
  <b>Turkish Tool Calling & Fine-Tuning System | Türkçe Araç Çağırıcı ve İnce Ayar Sistemi</b><br>
  Built on <a href="https://github.com/cactus-compute/needle">Cactus Compute Needle</a> (<code>cactus-needle</code>)
</p>

<p align="center">
  <a href="#-english"><b>English</b></a>  |  <a href="#-türkçe"><b>Türkçe</b></a>
</p>

---

<a name="-english"></a>

## 🌐 English

### Overview

**[Download Needle-TR Lite](https://huggingface.co/emrekayik/needle-tr/resolve/lite-v1.2.0/needle3-tr-lite.cact)** (54.5 MB, 19 layers). Lite is 14.1% smaller than the default model. [Usage and evaluation](https://github.com/emrekayik/needle-tr/blob/lite-v1.2.0/benchmarks/LITE.md)

`needle-tr` runs Turkish tool calling on-device, generates synthetic data and trains Needle 3 LoRA adapters. Ollama export creates a prompt and schema for a separate base model or GGUF file.

The project builds upon and extends the lightweight on-device foundation model **[Needle](https://github.com/cactus-compute/needle)** (`cactus-needle`) by [Cactus Compute](https://github.com/cactus-compute/needle), bringing specialized Turkish language understanding, dataset pipelines, and training utilities.

---

### 🚀 Key Features

- **Example tools** simulate weather, messages and alarms. The calculator evaluates bounded arithmetic expressions locally.
- **Synthetic Data Generator:** Dataset synthesis (`data/train.jsonl`, `data/val.jsonl`) using seed templates and local Ollama LLMs (`qwen2.5:7b`, etc.).
- **Training** uses Needle 3 with JAX, Flax and LoRA.
- **Ollama Modelfile Export:** Automatic generation of optimized `Modelfile` configs ready for `ollama create`.
- **On-Device Agent:** Native Python agent execution powered by `cactus-needle` for fast, lightweight local inference.
- **Automated Benchmark & Charts:** Built-in benchmarking suite measuring tool accuracy, argument matching, JSON validity, and latency, generating vector SVG reports.
- **Release Automation:** Single-command SemVer bumping, git tagging, and GitHub Actions publishing to PyPI.

---

### 📦 Installation

Install the runtime and CLI with pip.

```bash
pip install needle-tr
```

For **fine-tuning** and **Hugging Face** training dependencies:

```bash
pip install "needle-tr[train]"
```

Or for development with [uv](https://github.com/astral-sh/uv):

```bash
git clone https://github.com/emrekayik/needle-tr.git
cd needle-tr
uv sync --extra train
```

---

### 🛠️ CLI Usage

All operations are accessible through the `needle-tr` CLI:

#### 1. Synthetic Data Generation

```bash
# Using local seed data
uv run needle-tr generate-data

# Augmented data generation using a local Ollama model
uv run needle-tr generate-data --use-ollama --ollama-model qwen2.5:7b
```

#### 2. Fine-Tuning & Hugging Face Upload

```bash
# Validate training data and settings
uv run needle-tr train --dry-run

# Run LoRA training
uv run --extra train needle-tr train --epochs 3

# Train and upload the compiled model
uv run --extra train needle-tr train --push-to-hub --hub-repo username/needle-tr
```

#### 3. Export to Ollama

```bash
# Generate Modelfile
uv run needle-tr export-ollama --base-model qwen2.5:7b --model-name needle-tr

# Register and test in Ollama
ollama create needle-tr -f Modelfile
ollama run needle-tr "25 * 4 hesapla"
```

#### 4. Automated Benchmark

```bash
# Score model predictions without shortcuts or tool execution
uv run needle-tr benchmark --target model --suite --no-readme --chart model.svg
uv run needle-tr benchmark --target agent --suite --no-readme --chart agent.svg

# Evaluate Ollama model
uv run needle-tr benchmark --target ollama --ollama-model needle-tr --no-readme --chart ollama.svg
```

#### 5. Release & Publishing

```bash
# All-in-one release command: bumps version, tags git, cleans dist, builds & publishes to PyPI
./release.sh          # Patch bump (e.g., 0.1.5 -> 0.1.6)
./release.sh minor    # Minor bump (e.g., 0.1.5 -> 0.2.0)

# Or via Python CLI:
uv run needle-tr release patch --push
```

---

### Create a project and try the CLI

```bash
uv run needle-tr version
uv run needle-tr doctor
uv run needle-tr init demo
uv run needle-tr add-tool fiyat_sorgula --directory demo
uv run python demo/app.py "Stok sorgula: Kalem"
uv run needle-tr chat --preview
```

Run these commands from the repository root. The generated project targets Needle-TR 1.3.0. Edit `demo/araclar/fiyat_sorgula.py` to replace the sample echo function. Keep the function name identical to the file stem. The app imports each public Python module in `araclar/` and previews calls. Use trusted project files only.

`chat` uses built-in tools and treats each line independently. Use `/tools` to list tools, `/exit` to quit, and `--weights FILE` for a local model. Omit `--preview` to run tools. `doctor` checks installed packages and local weight selection without downloading a model.

### Manage local models

```bash
uv run needle-tr models list
uv run needle-tr models pull lite
uv run needle-tr models use lite
uv run needle-tr models info
uv run needle-tr models info lite
uv run needle-tr models pull standard
uv run needle-tr models use standard
uv run needle-tr models remove lite
uv run needle-tr models use auto
```

`pull` checks the file size and SHA-256 before installation. `use` saves a selection for new agents. `list` reports managed installations only. Files live in `~/.cache/needle-tr/models`. Set `NEEDLE_TR_HOME` to change the parent directory.

Explicit `weights=` or `--weights` takes priority, followed by a valid `NEEDLE_TR_WEIGHTS` path, then the saved selection. In `auto` mode the agent checks project weights first, then a managed standard model and finally Hugging Face. Removing a selected model restores `auto`. Project files and the shared Hugging Face cache are preserved.

### 🐍 Python Agent Usage

Run on-device inference using the Python library:

```python
from needle_tr import agent

# Turkish weather inquiry
result = agent.run("İstanbul'da hava durumu nasıl?")
print("Weather Result:", result["results"])

# Mathematical computation
calc_result = agent.run("25 * 4 hesapla")
print("Calculation:", calc_result["results"])
```

Or run the pre-configured CLI agent:

```bash
uv run needle-agent
```

### Turkish commands

The built-in agent recognizes Turkish number words from 0 to 999, simple arithmetic, percentages and common alarm times. ASCII spellings are supported. The alarm is simulated. Today and tomorrow are labels only. Use `shortcuts=False` to evaluate the raw model. Custom tool lists skip these rules.

```python
from needle_tr import parse_turkish_command

print(parse_turkish_command("yarin sabah yedi bucuga alarm kursana"))
# {'name': 'set_alarm', 'arguments': {'time': '07:30', 'label': 'Yarın'}}
print(parse_turkish_command("iki yüz ellinin yüzde on sekizi kaç"))
# {'name': 'calculate', 'arguments': {'expression': '250 * 18 / 100'}}
```

### Add your own tool

Decorate a typed Python function with `@tool` and pass it to `Agent`. Use `preview()` to inspect calls without executing them. Each `run()` makes a new prediction and may execute tools automatically.

```python
from needle_tr import Agent, tool

@tool
def stok_sorgula(urun: str) -> dict:
    """Ürünün stokta kaç adet kaldığını sorgular."""
    stok = {"kalem": 12, "defter": 0}
    return {"urun": urun, "adet": stok.get(urun.strip().lower())}

ajan = Agent(tools=[stok_sorgula])
print(ajan.preview("Stok sorgula: Kalem"))
print(ajan.run("Stok sorgula: Kalem")["results"])
```

Passing `tools` replaces the default list. Use `tools=[*ACTIVE_TOOLS, stok_sorgula]` to keep the built-ins after importing `ACTIVE_TOOLS` from `needle_tr.tools`. Run the [complete example](https://github.com/emrekayik/needle-tr/blob/v1.3.0/examples/stok_sorgula.py) from the repository root.

```bash
uv run python examples/stok_sorgula.py --schema
uv run python examples/stok_sorgula.py "Stok sorgula: Kalem"
```

---

<a id="benchmark"></a>

<!-- BENCHMARK_START -->
### v1.3.0 benchmark · 15 December 2026

**90 reference queries.** Standard and Lite used the same weights as v1.2.0. The agent enables Turkish rules. Model mode disables them. Both modes scored the same number of exact matches on this set.

| Weights | Mode | Correct decision | Exact match | Median | P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Standard | Model | 69/90 (76.7%) | 65/90 (72.2%) | 67.9 ms | 117.8 ms |
| Standard | Agent | 69/90 (76.7%) | 65/90 (72.2%) | 73.2 ms | 173.2 ms |
| Lite | Model | 70/90 (77.8%) | 66/90 (73.3%) | 74.3 ms | 205.3 ms |
| Lite | Agent | 70/90 (77.8%) | 66/90 (73.3%) | 61.2 ms | 103.7 ms |

**20 additional Turkish commands.** On this separate set of alarm, arithmetic and no-action prompts, the rules increased exact matches from 1 to 13 for Standard and from 2 to 14 for Lite. These examples target the new parser and do not estimate overall accuracy.

![Exact matches on the 20-command set](https://raw.githubusercontent.com/emrekayik/needle-tr/main/benchmark_results.svg)

On the reference set, all four configurations correctly abstained on only 9 of 18 no-action queries. Review calls before execution. The 90 queries were used for model selection. Exact matches require the right decision and all arguments.

Each configuration ran three times on macOS arm64. Counts were identical across runs. Median and P95 cover 270 warm first decisions per configuration, excluding tool execution. [Method, predictions and reproduction steps](https://github.com/emrekayik/needle-tr/tree/main/benchmarks/v1.3.0)
<!-- BENCHMARK_END -->

---

### 📚 Detailed Documentation

For step-by-step training architecture and dataset formatting, see [FINETUNE_GUIDE.md](https://github.com/emrekayik/needle-tr/blob/v1.3.0/FINETUNE_GUIDE.md).

---

### 🙏 References & Acknowledgements

- **[Cactus Compute - Needle](https://github.com/cactus-compute/needle):** Lightweight on-device function and tool calling foundation library (`cactus-needle`).

<br>

---

---

<a name="-türkçe"></a>

## 🇹🇷 Türkçe

### Genel Bakış

**[Needle-TR Lite indir](https://huggingface.co/emrekayik/needle-tr/resolve/lite-v1.2.0/needle3-tr-lite.cact)** (54,5 MB, 19 katman). Lite, varsayılan modelden %14,1 daha küçük. [Kullanım ve ölçümler](https://github.com/emrekayik/needle-tr/blob/lite-v1.2.0/benchmarks/LITE.md)

`needle-tr` cihaz üzerinde Türkçe araç çağırma, sentetik veri üretimi ve Needle 3 için LoRA eğitimi sağlar. Ollama komutu ayrı bir temel model veya GGUF için istem ve araç şeması üretir. `.cact` dosyasını dönüştürmez.

Proje, [Cactus Compute](https://github.com/cactus-compute/needle) tarafından geliştirilen ve doğrudan yerel donanımda çalışan **on-device** (cihaz üstü) araç çağırma modeli **[Needle](https://github.com/cactus-compute/needle)** (`cactus-needle`) altyapısını temel alarak Türkçe dil desteği, veri üretim bantları ve eğitim araçlarıyla genişletilmiştir.

---

### 🚀 Öne Çıkan Özellikler

- **Örnek araçlar** hava, mesaj ve alarm işlemlerini simüle eder. Hesap makinesi sınırlı aritmetik ifadeleri yerel olarak işler.
- **Sentetik Veri Üretici (`Synthetic Dataset Generator`):** **Seed** (tohum / başlangıç) veriler ve yerel Ollama modelleri (`qwen2.5:7b` vb.) desteğiyle Türkçe veri seti çoğaltma (`data/train.jsonl`, `data/val.jsonl`).
- **Eğitim** Needle 3 üzerinde JAX, Flax ve LoRA kullanır.
- **Ollama Dağıtımı (`Ollama Deployment`):** Eğitilen modeller için optimize edilmiş `Modelfile` şablonunu otomatik üretme.
- **Cihaz Üstü Ajan (`On-Device Agent`):** `cactus-needle` ile buluta bağımlı olmadan hızlı ve yerel **inference** (model çıkarımı / tahmin yürütme).
- **Otomatik Başarım Testi (`Benchmark Suite`):** Araç seçim doğruluğu (`tool accuracy`), parametre eşleşmesi (`argument match`) ve **latency** (yanıt gecikme süresi) ölçen, vektörel SVG grafik üreten yerleşik test aracı.
- **Sürüm Yönetimi (`Release Management`):** Tek komutla sürüm artırma (`version bump`), Git etiketi (`tag`) ve GitHub Actions üzerinden PyPI'ye otomatik **release** (sürüm yayınlama).

---

### 📦 Kurulum

Ajanı ve komut satırı aracını pip ile kurabilirsiniz.

```bash
pip install needle-tr
```

**Fine-tuning** (ince ayar) ve **Hugging Face** eğitim kütüphaneleriyle birlikte kurulum:

```bash
pip install "needle-tr[train]"
```

Geliştirici ortamı için [uv](https://github.com/astral-sh/uv) ile senkronize edin:

```bash
git clone https://github.com/emrekayik/needle-tr.git
cd needle-tr
uv sync --extra train
```

---

### 🛠️ CLI (Komut Satırı) Kullanımı

Tüm işlemler `needle-tr` komut arayüzü ile yönetilebilir:

#### 1. Sentetik Veri Üretimi (`Dataset Generation`)

```bash
# Yerel tohum verileri kullanarak temel veri seti üret
uv run needle-tr generate-data

# Yerel Ollama modeli kullanarak verileri çeşitlendir ve çoğalt
uv run needle-tr generate-data --use-ollama --ollama-model qwen2.5:7b
```

#### 2. İnce Ayar Eğitimi & Hugging Face Dağıtımı (`Fine-Tuning & Hub Push`)

```bash
# Eğitim verisi ve ayarları doğrula
uv run needle-tr train --dry-run

# LoRA eğitimini başlat
uv run --extra train needle-tr train --epochs 3

# Derlenen modeli Hugging Face üzerine yükle
uv run --extra train needle-tr train --push-to-hub --hub-repo kullanici_adi/needle-tr
```

#### 3. Ollama Ortamına Aktarım (`Ollama Export`)

```bash
# Modelfile dosyasını oluştur
uv run needle-tr export-ollama --base-model qwen2.5:7b --model-name needle-tr

# Ollama üzerinde modeli derle ve çalıştır
ollama create needle-tr -f Modelfile
ollama run needle-tr "25 * 4 hesapla"
```

#### 4. Başarım ve Hız Testi (`Benchmark`)

```bash
# Modeli kural tabanlı kestirmeler ve araç çalıştırma olmadan ölç
uv run needle-tr benchmark --target model --suite --no-readme --chart model.svg
uv run needle-tr benchmark --target agent --suite --no-readme --chart agent.svg

# Ollama modelini test et
uv run needle-tr benchmark --target ollama --ollama-model needle-tr --no-readme --chart ollama.svg
```

#### 5. Sürüm Yayınlama (`Release & Publish`)

```bash
# Tek komutla sürüm artırma, git etiketleme, paket derleme ve PyPI yayını:
./release.sh          # Patch artırma (örn: 0.1.5 -> 0.1.6)
./release.sh minor    # Minor artırma (örn: 0.1.5 -> 0.2.0)

# Veya Python CLI üzerinden:
uv run needle-tr release patch --push
```

---

### Proje oluşturma ve terminal kullanımı

```bash
uv run needle-tr version
uv run needle-tr doctor
uv run needle-tr init demo
uv run needle-tr add-tool fiyat_sorgula --directory demo
uv run python demo/app.py "Stok sorgula: Kalem"
uv run needle-tr chat --preview
```

Komutları depo kökünde çalıştırın. Oluşturulan projenin bağımlılık dosyası Needle-TR 1.3.0 sürümünü hedefliyor. `demo/araclar/fiyat_sorgula.py` içindeki örnek fonksiyon kendisine verilen metni döndürür. Kendi işleminizi yazarken fonksiyon adıyla dosya adını aynı tutun. `app.py`, `araclar/` içinde adı alt çizgiyle başlamayan Python modüllerini içe aktarır ve önerilen çağrıları gösterir. Yalnızca güvendiğiniz proje dosyalarını çalıştırın.

`chat` yerleşik araçları kullanır. Her satır bağımsız bir sorgudur. `/tools` araçları listeler, `/exit` oturumu kapatır. Yerel model için `--weights DOSYA` ekleyin. Araçları çalıştırmak için `--preview` seçeneğini kaldırın. `doctor` kurulu paketleri ve yerel ağırlık seçimini model indirmeden denetler.

### Yerel model yönetimi

```bash
uv run needle-tr models list
uv run needle-tr models pull lite
uv run needle-tr models use lite
uv run needle-tr models info
uv run needle-tr models info lite
uv run needle-tr models pull standard
uv run needle-tr models use standard
uv run needle-tr models remove lite
uv run needle-tr models use auto
```

`pull` modeli indirip boyutunu ve SHA-256 özetini doğrular. `use` seçimi yeni ajanlar için kaydeder. `list` yalnızca model yöneticisinin kurduğu kopyaları listeler. Kurulum dizini `~/.cache/needle-tr/models` olup üst dizini `NEEDLE_TR_HOME` ile değiştirebilirsiniz.

Öncelik sırası açıkça verilen `weights=` veya `--weights` yolu, geçerli `NEEDLE_TR_WEIGHTS` yolu ve kaydedilen seçimdir. `auto` önce proje ağırlıklarını, ardından kurulu Standart modeli ve son olarak Hugging Face’i dener. Seçili modeli kaldırınca `auto` etkinleşir. Projedeki ağırlıklar ve ortak Hugging Face önbelleği korunur.

### 🐍 Python Ajanı Kullanımı (`On-Device Inference`)

Python kodunuz içerisinden yerel **tool calling** (araç çağırma) ajanını çalıştırma:

```python
from needle_tr import agent

# Türkçe hava durumu sorgusu
cevap = agent.run("İstanbul'da hava durumu nasıl?")
print("Hava Durumu:", cevap["results"])

# Matematiksel hesaplama sorgusu
hesap = agent.run("25 * 4 hesapla")
print("Hesaplama Sonucu:", hesap["results"])
```

Hazır terminal ajanıyla denemek için:

```bash
uv run needle-agent
```

### Türkçe komutlar

Yerleşik ajan 0–999 arasındaki yazıyla belirtilmiş sayıları, iki sayılı dört işlemleri, yüzdeleri ve bazı saat ifadelerini tanır. Türkçe karakterler olmadan da deneyebilirsiniz. Alarm bir simülasyondur. “Bugün” ve “Yarın” yalnızca etikete yazılır. Ham modeli ölçmek için `shortcuts=False` kullanın. Özel araç listelerinde bu kurallar devreye girmez.

```python
from needle_tr import parse_turkish_command

print(parse_turkish_command("yarin sabah yedi bucuga alarm kursana"))
# {'name': 'set_alarm', 'arguments': {'time': '07:30', 'label': 'Yarın'}}
print(parse_turkish_command("iki yüz ellinin yüzde on sekizi kaç"))
# {'name': 'calculate', 'arguments': {'expression': '250 * 18 / 100'}}
```

### Kendi aracınızı ekleyin

Fonksiyonunuzu `@tool` ile tanımlayıp `Agent` listesine ekleyin. `preview()` önerileri aracı çalıştırmadan gösterir. Her `run()` yeni bir tahmin üretir ve araçları otomatik çalıştırabilir.

```python
from needle_tr import Agent, tool

@tool
def stok_sorgula(urun: str) -> dict:
    """Ürünün stokta kaç adet kaldığını sorgular."""
    stok = {"kalem": 12, "defter": 0}
    return {"urun": urun, "adet": stok.get(urun.strip().lower())}

ajan = Agent(tools=[stok_sorgula])
print(ajan.preview("Stok sorgula: Kalem"))
print(ajan.run("Stok sorgula: Kalem")["results"])
```

Verdiğiniz liste varsayılan araçların yerini alır. [Adım adım rehber](https://github.com/emrekayik/needle-tr/blob/v1.3.0/FINETUNE_GUIDE.md#ozel-arac) şema oluşturmayı, mevcut araçları korumayı ve eğitim örneği hazırlamayı gösterir. [Çalışan örneği](https://github.com/emrekayik/needle-tr/blob/v1.3.0/examples/stok_sorgula.py) proje kökünde deneyebilirsiniz.

```bash
uv run python examples/stok_sorgula.py --schema
uv run python examples/stok_sorgula.py "Stok sorgula: Kalem"
```

---

<!-- BENCHMARK_TR_START -->
### v1.3.0 ölçümleri · 15 Aralık 2026

**90 referans sorgusu.** Standart ve Lite ağırlıkları v1.2.0 ile aynı. Ajan kipinde Türkçe kurallar açık, model kipinde kapalı. Bu sette kurallar iki modelin de tam eşleşme sayısını değiştirmedi.

| Ağırlık | Kip | Doğru karar | Tam eşleşme | Medyan | P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Standart | Model | 69/90 (%76,7) | 65/90 (%72,2) | 67,9 ms | 117,8 ms |
| Standart | Ajan | 69/90 (%76,7) | 65/90 (%72,2) | 73,2 ms | 173,2 ms |
| Lite | Model | 70/90 (%77,8) | 66/90 (%73,3) | 74,3 ms | 205,3 ms |
| Lite | Ajan | 70/90 (%77,8) | 66/90 (%73,3) | 61,2 ms | 103,7 ms |

**20 ek Türkçe komut.** Alarm, matematik ve işlem gerektirmeyen ifadelerden oluşan ayrı sette kurallar tam eşleşmeyi Standart modelde 1’den 13’e, Lite’ta 2’den 14’e çıkardı. Bu örnekler yeni komut kurallarını sınamak için seçildi. Sonuçlar genel doğruluk tahmini olarak yorumlanmamalı.

![20 komutta tam eşleşme](https://raw.githubusercontent.com/emrekayik/needle-tr/main/benchmark_results.svg)

Referans setinde dört yapılandırma da işlem gerektirmeyen 18 sorgunun yalnızca 9’unda çağrı yapmaktan kaçındı. Gerçek işlemlerden önce çağrıları doğrulayın. Bu 90 sorgu daha önce model seçiminde kullanıldı. Tam eşleşme için hem karar hem tüm argümanlar doğru olmalı.

Her yapılandırmayı macOS arm64 üzerinde üç kez çalıştırdık. Her turda aynı sayıda doğru karar ve tam eşleşme elde edildi. Medyan ve P95, her yapılandırma için ısınma sonrası 270 ilk kararın süresini gösterir. Araçlar çalıştırılmadı. [Yöntem, tahminler ve tekrarlama adımları](https://github.com/emrekayik/needle-tr/tree/main/benchmarks/v1.3.0)
<!-- BENCHMARK_TR_END -->

---

### 📚 Detaylı Rehber

Model eğitimi mimarisi, veri formatları ve hiperparametreler için [FINETUNE_GUIDE.md](https://github.com/emrekayik/needle-tr/blob/v1.3.0/FINETUNE_GUIDE.md) dokümanını inceleyebilirsiniz.

---

### 🙏 Referanslar & Teşekkürler

- **[Cactus Compute - Needle](https://github.com/cactus-compute/needle):** Cihaz üzerinde (**on-device**) çalışan hafif ve verimli fonksiyon / araç çağırma (**tool calling**) temel kütüphanesi (`cactus-needle`).
