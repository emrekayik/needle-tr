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
uv run needle-tr benchmark --target model --suite
uv run needle-tr benchmark --target agent --suite --no-readme --chart agent.svg

# Evaluate Ollama model
uv run needle-tr benchmark --target ollama --ollama-model needle-tr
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

### Add your own tool

Define a typed Python function with a short docstring. Pass it to `create_agent` and inspect the proposed calls before running any tool.

```python
from needle_tr import create_agent

def stok_sorgula(urun: str) -> dict:
    """Ürünün stokta kaç adet kaldığını sorgular."""
    stok = {"kalem": 12, "defter": 0}
    return {"urun": urun, "adet": stok.get(urun.strip().lower())}

ajan = create_agent(tools=[stok_sorgula])
print(ajan.run("Stok sorgula: Kalem", max_steps=0)["function_calls"])
```

Passing `tools` replaces the default list. Use `tools=[*ACTIVE_TOOLS, stok_sorgula]` to keep the built-ins after importing `ACTIVE_TOOLS` from `needle_tr.tools`. Run the [complete example](https://github.com/emrekayik/needle-tr/blob/v1.2.0/examples/stok_sorgula.py) from the repository root.

```bash
uv run python examples/stok_sorgula.py --schema
uv run python examples/stok_sorgula.py "Stok sorgula: Kalem"
```

---

<a id="benchmark"></a>

<!-- BENCHMARK_START -->
### Benchmark results

![Model comparison](https://raw.githubusercontent.com/emrekayik/needle-tr/v1.2.0/benchmark_results.svg)

| First model decision | v1.1.0 | v1.2.0 |
| --- | ---: | ---: |
| Correct tool or abstention | 57/90 (63.3%) | 68/90 (75.6%) |
| Exact match including arguments | 22/90 (24.4%) | 64/90 (71.1%) |
| Correct abstention | 0/18 | 9/18 |

Both models were rescored with shortcuts disabled. The 50 built-in and 40 additional queries were used for model selection. Weather tool selection fell from 14/18 to 11/18. Check proposed calls before performing real actions. [Methods](https://github.com/emrekayik/needle-tr/blob/v1.2.0/benchmarks/TRAINING.md) · [Predictions](https://github.com/emrekayik/needle-tr/blob/v1.2.0/benchmarks/tr-v3.json) · [Weights](https://huggingface.co/emrekayik/needle-tr/tree/v1.2.0)
<!-- BENCHMARK_END -->

---

### 📚 Detailed Documentation

For step-by-step training architecture and dataset formatting, see [FINETUNE_GUIDE.md](https://github.com/emrekayik/needle-tr/blob/v1.2.0/FINETUNE_GUIDE.md).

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
uv run needle-tr benchmark --target model --suite
uv run needle-tr benchmark --target agent --suite --no-readme --chart agent.svg

# Ollama modelini test et
uv run needle-tr benchmark --target ollama --ollama-model needle-tr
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

### Kendi aracınızı ekleyin

Parametre türlerini ve aracın görevini belirten kısa bir açıklama yazın. Fonksiyonu `create_agent` ile kaydedin. Önce modelin hangi çağrıyı önerdiğini inceleyin.

```python
from needle_tr import create_agent

def stok_sorgula(urun: str) -> dict:
    """Ürünün stokta kaç adet kaldığını sorgular."""
    stok = {"kalem": 12, "defter": 0}
    return {"urun": urun, "adet": stok.get(urun.strip().lower())}

ajan = create_agent(tools=[stok_sorgula])
print(ajan.run("Stok sorgula: Kalem", max_steps=0)["function_calls"])
```

Verdiğiniz liste varsayılan araçların yerini alır. [Adım adım rehber](https://github.com/emrekayik/needle-tr/blob/v1.2.0/FINETUNE_GUIDE.md#ozel-arac) şema oluşturmayı, mevcut araçları korumayı ve eğitim örneği hazırlamayı gösterir. [Çalışan örneği](https://github.com/emrekayik/needle-tr/blob/v1.2.0/examples/stok_sorgula.py) proje kökünde deneyebilirsiniz.

```bash
uv run python examples/stok_sorgula.py --schema
uv run python examples/stok_sorgula.py "Stok sorgula: Kalem"
```

---

<!-- BENCHMARK_TR_START -->
### Model karşılaştırması

![Model karşılaştırması](https://raw.githubusercontent.com/emrekayik/needle-tr/v1.2.0/benchmark_results.svg)

| İlk model kararı | v1.1.0 | v1.2.0 |
| --- | ---: | ---: |
| Doğru araç veya çağrıdan kaçınma | 57/90 (%63,3) | 68/90 (%75,6) |
| Argümanlar dahil tam eşleşme | 22/90 (%24,4) | 64/90 (%71,1) |
| Gereksiz çağrıdan kaçınma | 0/18 | 9/18 |

İki modeli de kestirmeler kapalıyken yeniden ölçtük. Model seçiminde 50 yerleşik ve 40 ek sorguyu kullandık. Hava durumu aracı seçiminde başarı 14/18’den 11/18’e düştü. Gerçek işlemlerden önce çağrıları doğrulayın. [Yöntem](https://github.com/emrekayik/needle-tr/blob/v1.2.0/benchmarks/TRAINING.md) · [Tahminler](https://github.com/emrekayik/needle-tr/blob/v1.2.0/benchmarks/tr-v3.json) · [Ağırlıklar](https://huggingface.co/emrekayik/needle-tr/tree/v1.2.0)
<!-- BENCHMARK_TR_END -->

---

### 📚 Detaylı Rehber

Model eğitimi mimarisi, veri formatları ve hiperparametreler için [FINETUNE_GUIDE.md](https://github.com/emrekayik/needle-tr/blob/v1.2.0/FINETUNE_GUIDE.md) dokümanını inceleyebilirsiniz.

---

### 🙏 Referanslar & Teşekkürler

- **[Cactus Compute - Needle](https://github.com/cactus-compute/needle):** Cihaz üzerinde (**on-device**) çalışan hafif ve verimli fonksiyon / araç çağırma (**tool calling**) temel kütüphanesi (`cactus-needle`).
