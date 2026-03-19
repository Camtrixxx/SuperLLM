import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional

import httpx


try:
    from transformers import AutoTokenizer
except Exception:
    AutoTokenizer = None


@dataclass
class RequestMetrics:
    request_id: int
    ok: bool
    error: Optional[str]

    concurrency: int
    stream: bool

    prompt_chars: int
    output_chars: int

    prompt_tokens: int
    output_tokens: int
    total_tokens: int

    start_ts: float
    end_ts: float
    latency: float

    ttft: Optional[float]
    inter_token_latency_avg: Optional[float]

    chunks: int


def percentile(values: List[float], p: float) -> Optional[float]:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    values = sorted(values)
    k = (len(values) - 1) * p
    f = int(k)
    c = min(f + 1, len(values) - 1)
    if f == c:
        return values[f]
    return values[f] + (values[c] - values[f]) * (k - f)


def safe_mean(values: List[float]) -> Optional[float]:
    return statistics.mean(values) if values else None


def safe_stdev(values: List[float]) -> Optional[float]:
    return statistics.stdev(values) if len(values) > 1 else 0.0 if values else None


class TokenCounter:
    def __init__(self, tokenizer_path: Optional[str] = None):
        self.tokenizer = None
        if tokenizer_path and AutoTokenizer is not None:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    tokenizer_path,
                    trust_remote_code=True,
                )
            except Exception as e:
                print(f"[WARN] tokenizer 加载失败，将退化为字符统计: {e}")

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.tokenizer is None:
            # 没 tokenizer 时用字符数兜底，不精确，但能跑
            return len(text)
        return len(self.tokenizer.encode(text, add_special_tokens=False))


def build_payload(
    model: str,
    prompt: str,
    stream: bool,
    max_tokens: Optional[int],
    temperature: Optional[float],
    top_p: Optional[float],
    session_id: Optional[str],
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt},
        ],
        "stream": stream,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    if session_id is not None:
        payload["session_id"] = session_id
    return payload


def parse_sse_data_line(line: str) -> Optional[str]:
    line = line.strip()
    if not line.startswith("data: "):
        return None
    return line[len("data: ") :]


async def run_non_stream_request(
    client: httpx.AsyncClient,
    url: str,
    request_id: int,
    prompt: str,
    model: str,
    token_counter: TokenCounter,
    concurrency: int,
    max_tokens: Optional[int],
    temperature: Optional[float],
    top_p: Optional[float],
    session_prefix: str,
) -> RequestMetrics:
    payload = build_payload(
        model=model,
        prompt=prompt,
        stream=False,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        session_id=f"{session_prefix}-{request_id}",
    )

    prompt_tokens = token_counter.count(prompt)
    start_ts = time.perf_counter()

    try:
        resp = await client.post(url, json=payload)
        end_ts = time.perf_counter()
        latency = end_ts - start_ts

        resp.raise_for_status()
        data = resp.json()

        output_text = ""
        choices = data.get("choices", [])
        if choices:
            output_text = choices[0].get("message", {}).get("content", "")

        output_tokens = token_counter.count(output_text)

        return RequestMetrics(
            request_id=request_id,
            ok=True,
            error=None,
            concurrency=concurrency,
            stream=False,
            prompt_chars=len(prompt),
            output_chars=len(output_text),
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            total_tokens=prompt_tokens + output_tokens,
            start_ts=start_ts,
            end_ts=end_ts,
            latency=latency,
            ttft=None,
            inter_token_latency_avg=None,
            chunks=1,
        )
    except Exception as e:
        end_ts = time.perf_counter()
        return RequestMetrics(
            request_id=request_id,
            ok=False,
            error=str(e),
            concurrency=concurrency,
            stream=False,
            prompt_chars=len(prompt),
            output_chars=0,
            prompt_tokens=prompt_tokens,
            output_tokens=0,
            total_tokens=prompt_tokens,
            start_ts=start_ts,
            end_ts=end_ts,
            latency=end_ts - start_ts,
            ttft=None,
            inter_token_latency_avg=None,
            chunks=0,
        )


async def run_stream_request(
    client: httpx.AsyncClient,
    url: str,
    request_id: int,
    prompt: str,
    model: str,
    token_counter: TokenCounter,
    concurrency: int,
    max_tokens: Optional[int],
    temperature: Optional[float],
    top_p: Optional[float],
    session_prefix: str,
) -> RequestMetrics:
    payload = build_payload(
        model=model,
        prompt=prompt,
        stream=True,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        session_id=f"{session_prefix}-{request_id}",
    )

    prompt_tokens = token_counter.count(prompt)
    start_ts = time.perf_counter()
    first_token_ts: Optional[float] = None
    chunk_times: List[float] = []
    output_parts: List[str] = []
    chunks = 0

    try:
        async with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()

            async for raw_line in resp.aiter_lines():
                if not raw_line:
                    continue
                data_str = parse_sse_data_line(raw_line)
                if data_str is None:
                    continue
                if data_str == "[DONE]":
                    break

                chunk = json.loads(data_str)
                choices = chunk.get("choices", [])
                if not choices:
                    continue

                delta = choices[0].get("delta", {})
                content = delta.get("content", "")

                # role chunk 也会先来一次，这里只统计真正 content 到达时间
                if content:
                    now = time.perf_counter()
                    if first_token_ts is None:
                        first_token_ts = now
                    chunk_times.append(now)
                    output_parts.append(content)
                    chunks += 1

        end_ts = time.perf_counter()
        output_text = "".join(output_parts)
        output_tokens = token_counter.count(output_text)

        inter_token_latency_avg = None
        if len(chunk_times) >= 2:
            deltas = [
                chunk_times[i] - chunk_times[i - 1]
                for i in range(1, len(chunk_times))
            ]
            inter_token_latency_avg = sum(deltas) / len(deltas)

        ttft = (first_token_ts - start_ts) if first_token_ts is not None else None

        return RequestMetrics(
            request_id=request_id,
            ok=True,
            error=None,
            concurrency=concurrency,
            stream=True,
            prompt_chars=len(prompt),
            output_chars=len(output_text),
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            total_tokens=prompt_tokens + output_tokens,
            start_ts=start_ts,
            end_ts=end_ts,
            latency=end_ts - start_ts,
            ttft=ttft,
            inter_token_latency_avg=inter_token_latency_avg,
            chunks=chunks,
        )
    except Exception as e:
        end_ts = time.perf_counter()
        return RequestMetrics(
            request_id=request_id,
            ok=False,
            error=str(e),
            concurrency=concurrency,
            stream=True,
            prompt_chars=len(prompt),
            output_chars=0,
            prompt_tokens=prompt_tokens,
            output_tokens=0,
            total_tokens=prompt_tokens,
            start_ts=start_ts,
            end_ts=end_ts,
            latency=end_ts - start_ts,
            ttft=None,
            inter_token_latency_avg=None,
            chunks=chunks,
        )


async def worker(
    sem: asyncio.Semaphore,
    client: httpx.AsyncClient,
    url: str,
    request_id: int,
    prompt: str,
    model: str,
    token_counter: TokenCounter,
    concurrency: int,
    stream: bool,
    max_tokens: Optional[int],
    temperature: Optional[float],
    top_p: Optional[float],
    session_prefix: str,
) -> RequestMetrics:
    async with sem:
        if stream:
            return await run_stream_request(
                client=client,
                url=url,
                request_id=request_id,
                prompt=prompt,
                model=model,
                token_counter=token_counter,
                concurrency=concurrency,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                session_prefix=session_prefix,
            )
        return await run_non_stream_request(
            client=client,
            url=url,
            request_id=request_id,
            prompt=prompt,
            model=model,
            token_counter=token_counter,
            concurrency=concurrency,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            session_prefix=session_prefix,
        )


def summarize(results: List[RequestMetrics], wall_time: float) -> Dict[str, Any]:
    success = [r for r in results if r.ok]
    failed = [r for r in results if not r.ok]

    latencies = [r.latency for r in success]
    ttfts = [r.ttft for r in success if r.ttft is not None]
    itls = [
        r.inter_token_latency_avg
        for r in success
        if r.inter_token_latency_avg is not None
    ]

    total_prompt_tokens = sum(r.prompt_tokens for r in success)
    total_output_tokens = sum(r.output_tokens for r in success)
    total_tokens = sum(r.total_tokens for r in success)

    req_count = len(results)
    success_count = len(success)
    fail_count = len(failed)

    return {
        "requests_total": req_count,
        "requests_success": success_count,
        "requests_failed": fail_count,
        "success_rate": success_count / req_count if req_count else 0.0,
        "wall_time_sec": wall_time,
        "request_throughput_rps": success_count / wall_time if wall_time > 0 else 0.0,
        "prompt_token_throughput_tps": total_prompt_tokens / wall_time if wall_time > 0 else 0.0,
        "output_token_throughput_tps": total_output_tokens / wall_time if wall_time > 0 else 0.0,
        "total_token_throughput_tps": total_tokens / wall_time if wall_time > 0 else 0.0,
        "latency_avg_sec": safe_mean(latencies),
        "latency_std_sec": safe_stdev(latencies),
        "latency_p50_sec": percentile(latencies, 0.50),
        "latency_p90_sec": percentile(latencies, 0.90),
        "latency_p95_sec": percentile(latencies, 0.95),
        "latency_p99_sec": percentile(latencies, 0.99),
        "ttft_avg_sec": safe_mean(ttfts),
        "ttft_p50_sec": percentile(ttfts, 0.50),
        "ttft_p90_sec": percentile(ttfts, 0.90),
        "ttft_p95_sec": percentile(ttfts, 0.95),
        "inter_token_latency_avg_sec": safe_mean(itls),
        "total_prompt_tokens": total_prompt_tokens,
        "total_output_tokens": total_output_tokens,
        "total_tokens": total_tokens,
        "errors": [r.error for r in failed[:10]],
    }


async def benchmark_once(
    url: str,
    model: str,
    prompt: str,
    num_requests: int,
    concurrency: int,
    stream: bool,
    tokenizer_path: Optional[str],
    timeout: float,
    max_tokens: Optional[int],
    temperature: Optional[float],
    top_p: Optional[float],
    session_prefix: str,
) -> Dict[str, Any]:
    token_counter = TokenCounter(tokenizer_path=tokenizer_path)
    sem = asyncio.Semaphore(concurrency)

    limits = httpx.Limits(
        max_connections=max(concurrency * 2, 20),
        max_keepalive_connections=max(concurrency, 20),
    )

    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        tasks = []
        start_wall = time.perf_counter()

        for i in range(num_requests):
            tasks.append(
                asyncio.create_task(
                    worker(
                        sem=sem,
                        client=client,
                        url=url,
                        request_id=i,
                        prompt=prompt,
                        model=model,
                        token_counter=token_counter,
                        concurrency=concurrency,
                        stream=stream,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        session_prefix=session_prefix,
                    )
                )
            )

        results = await asyncio.gather(*tasks)
        end_wall = time.perf_counter()

    summary = summarize(results, end_wall - start_wall)
    return {
        "config": {
            "url": url,
            "model": model,
            "num_requests": num_requests,
            "concurrency": concurrency,
            "stream": stream,
            "timeout": timeout,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "prompt_chars": len(prompt),
            "prompt_preview": prompt[:100],
        },
        "summary": summary,
        "details": [asdict(r) for r in results],
    }


def print_summary(report: Dict[str, Any]) -> None:
    cfg = report["config"]
    s = report["summary"]

    print("\n" + "=" * 80)
    print("Benchmark Summary")
    print("=" * 80)
    print(f"URL                     : {cfg['url']}")
    print(f"Model                   : {cfg['model']}")
    print(f"Requests                : {cfg['num_requests']}")
    print(f"Concurrency             : {cfg['concurrency']}")
    print(f"Stream                  : {cfg['stream']}")
    print(f"Prompt chars            : {cfg['prompt_chars']}")
    print(f"Timeout(sec)            : {cfg['timeout']}")
    print("-" * 80)
    print(f"Success / Failed        : {s['requests_success']} / {s['requests_failed']}")
    print(f"Success rate            : {s['success_rate']:.4f}")
    print(f"Wall time(sec)          : {s['wall_time_sec']:.4f}")
    print(f"Request throughput(rps) : {s['request_throughput_rps']:.4f}")
    print(f"Prompt tok throughput   : {s['prompt_token_throughput_tps']:.4f} tok/s")
    print(f"Output tok throughput   : {s['output_token_throughput_tps']:.4f} tok/s")
    print(f"Total tok throughput    : {s['total_token_throughput_tps']:.4f} tok/s")
    print("-" * 80)
    print(f"Latency avg(sec)        : {s['latency_avg_sec']}")
    print(f"Latency p50(sec)        : {s['latency_p50_sec']}")
    print(f"Latency p90(sec)        : {s['latency_p90_sec']}")
    print(f"Latency p95(sec)        : {s['latency_p95_sec']}")
    print(f"Latency p99(sec)        : {s['latency_p99_sec']}")
    print("-" * 80)
    print(f"TTFT avg(sec)           : {s['ttft_avg_sec']}")
    print(f"TTFT p50(sec)           : {s['ttft_p50_sec']}")
    print(f"TTFT p90(sec)           : {s['ttft_p90_sec']}")
    print(f"TTFT p95(sec)           : {s['ttft_p95_sec']}")
    print(f"Inter-token avg(sec)    : {s['inter_token_latency_avg_sec']}")
    print("-" * 80)
    print(f"Total prompt tokens     : {s['total_prompt_tokens']}")
    print(f"Total output tokens     : {s['total_output_tokens']}")
    print(f"Total tokens            : {s['total_tokens']}")
    if s["errors"]:
        print("-" * 80)
        print("Sample errors:")
        for err in s["errors"]:
            print(f"  - {err}")


async def main_async(args: argparse.Namespace) -> None:
    all_reports = []

    if args.concurrency_list:
        concurrency_values = [int(x) for x in args.concurrency_list.split(",")]
    else:
        concurrency_values = [args.concurrency]

    for c in concurrency_values:
        report = await benchmark_once(
            url=args.url,
            model=args.model,
            prompt=args.prompt,
            num_requests=args.num_requests,
            concurrency=c,
            stream=args.stream,
            tokenizer_path=args.tokenizer,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            session_prefix=args.session_prefix,
        )
        print_summary(report)
        all_reports.append(report)

        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(all_reports, f, ensure_ascii=False, indent=2)

    if args.output:
        print(f"\n结果已保存到: {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark OpenAI-compatible /v1/chat/completions service"
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://127.0.0.1:8000/v1/chat/completions",
        help="目标接口地址",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="qwen2.5-14b-instruct-awq",
        help="请求里的 model 字段",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="请简要介绍操作系统的作用、核心组成以及典型功能。",
        help="测试 prompt",
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=20,
        help="总请求数",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="并发数",
    )
    parser.add_argument(
        "--concurrency-list",
        type=str,
        default="",
        help='批量压测并发，例如 "1,2,4,8"',
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="是否测试流式接口",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="单请求超时时间（秒）",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="",
        help="tokenizer 路径。建议填本地模型目录以统计 token",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="请求覆盖 max_tokens",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="请求覆盖 temperature",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="请求覆盖 top_p",
    )
    parser.add_argument(
        "--session-prefix",
        type=str,
        default="bench",
        help="session_id 前缀，避免串会话",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="结果输出到 json 文件",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main_async(args))