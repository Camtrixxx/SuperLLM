# 🚀 SuperLLM: High-Performance LLM Inference Service with vLLM

A high-performance LLM inference system built on **vLLM**, providing an **OpenAI-compatible API**, **streaming responses**, and a **benchmarking suite** for evaluating throughput, latency, and TTFT.

---

## ✨ Features

* ⚡ **High-performance inference** using vLLM (PagedAttention, continuous batching)
* 🔌 **OpenAI-compatible API** (`/v1/chat/completions`)
* 🌊 **Streaming responses (SSE)** with token-level output
* 💬 **Multi-turn conversation support** with session management
* 📊 **Built-in benchmarking system**

  * Throughput (tokens/sec, req/sec)
  * Latency (P50 / P95 / P99)
  * TTFT (Time to First Token)
* 🧠 **Singleton engine design** for efficient GPU utilization

---

## 🏗️ Architecture

```
Client (curl / script / frontend)
        ↓
FastAPI (OpenAI-compatible API)
        ↓
ChatService (session + prompt builder)
        ↓
EngineManager (singleton)
        ↓
vLLM Async Engine
        ↓
GPU (Qwen2.5-14B-AWQ)
```

---

## ⚙️ Tech Stack

* **LLM Engine**: vLLM
* **Model**: Qwen2.5-14B-Instruct-AWQ
* **Backend**: FastAPI
* **Concurrency**: AsyncIO
* **Optimization**:

  * AWQ quantization (Marlin kernel)
  * FlashAttention v2
  * CUDA Graph
  * Prefix caching
  * Continuous batching

---

## 📂 Project Structure

```
SuperLLM/
├── api/                # OpenAI-compatible API routes
├── service/            # Chat logic & session management
├── manager/            # Engine singleton manager
├── engine/             # vLLM wrapper
├── config/             # Model & runtime configs
├── scripts/            # Benchmark tools
├── main.py             # FastAPI entry
└── cli_chat.py         # CLI chat interface
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 2. Start the service

```bash
cd learn/SuperLLM
python main.py
```

Server will run at:

```
http://0.0.0.0:8000
```

---

### 3. Test API

#### ✅ Non-streaming

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5-14b-instruct-awq",
    "messages": [
      {"role": "user", "content": "介绍一下操作系统"}
    ]
  }'
```

---

#### 🌊 Streaming

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5-14b-instruct-awq",
    "messages": [
      {"role": "user", "content": "介绍一下操作系统"}
    ],
    "stream": true
  }'
```

---

## 📊 Benchmarking

Run performance evaluation:

```bash
python scripts/benchmark_http.py \
  --url http://127.0.0.1:8000/v1/chat/completions \
  --model qwen2.5-14b-instruct-awq \
  --num-requests 80 \
  --concurrency-list 1,2,4,8,12,16,24,32 \
  --stream \
  --tokenizer /path/to/model \
  --output bench_report.json
```

---

## 📈 Benchmark Results

### 🔹 Test Setup

* Model: Qwen2.5-14B-Instruct-AWQ
* Context: ~200 tokens/request (short context scenario)
* Mode: Streaming
* Concurrency: 1 → 32

---

### 🔥 Key Results

| Concurrency | Throughput (tok/s) | Avg Latency | TTFT     |
| ----------- | ------------------ | ----------- | -------- |
| 1           | 136                | 1.46s       | 0.03s    |
| 4           | 458                | 1.87s       | 0.046s   |
| 8           | **681 (peak)**     | 2.72s       | 0.10s    |
| 12          | 621                | 5.68s       | 0.73s ⚠️ |
| 32          | 582                | 20s         | 6.0s ❌   |

---

### 🎯 Key Findings

* ✅ **Optimal concurrency: 8**
* 🚀 Peak throughput: **~681 tokens/sec**
* ⚠️ Latency & TTFT degrade rapidly beyond concurrency 8
* 🧠 System is **compute-bound** under short context workload
* 📉 Throughput does not scale linearly with concurrency

---

## 🧠 System Insights

* **Concurrency ≠ Throughput**

  * Increasing concurrency beyond saturation reduces performance
* **TTFT is critical for user experience**
* **Short context → compute-bound**
* **Long context → KV cache-bound**
* **vLLM scheduler saturation causes latency spikes**

---

## 🔮 Future Work

* [ ] Chat template (tokenizer-based prompt)
* [ ] Multi-model routing
* [ ] Rate limiting & request queue
* [ ] Distributed inference (multi-GPU)
* [ ] Persistent session storage (Redis)
* [ ] Monitoring dashboard (Prometheus + Grafana)

---

## 🧾 Resume Highlight

> Built a high-performance LLM inference system using vLLM with OpenAI-compatible API and streaming support. Designed a benchmarking framework to evaluate throughput, latency, and TTFT, achieving peak throughput of ~681 tokens/sec at optimal concurrency.

---

## 📜 License

MIT License
