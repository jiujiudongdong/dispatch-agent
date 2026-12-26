"""Exercise real local cross-file QA, SSE ordering and actual model counters."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from playwright.sync_api import sync_playwright

from scripts.benchmark_qa import facts_present


def final_event(response):
    response.raise_for_status()
    return json.loads(
        next(
            block.split("data: ", 1)[1]
            for block in response.text.split("\n\n")
            if block.startswith("event: done")
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8012")
    parser.add_argument("--channel", default="chromium")
    parser.add_argument("--model", default="qwen3:4b-instruct-2507-q4_K_M")
    parser.add_argument("--output", type=Path, default=Path("data/reports/cross-browser.json"))
    parser.add_argument("--check-cache", action="store_true")
    args = parser.parse_args()
    if urlsplit(args.base_url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("Use a loopback demo server")
    base = args.base_url.rstrip("/")
    root = Path(__file__).resolve().parents[1]
    fixture = json.loads((root / "examples/performance_cases.json").read_text(encoding="utf8"))
    case = next(case for case in fixture["cases"] if case["id"] == "cross")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url=base, trust_env=False, timeout=180) as client:
        warm = final_event(
            client.post("/chat", json={"mode": "search", "question": case["question"]})
        )
        assert warm["route"] == "search" and len(warm["evidence"]) >= 2
        with sync_playwright() as p:
            browser = p.chromium.launch(
                **({"channel": args.channel} if args.channel != "chromium" else {}),
                args=["--no-proxy-server"],
            )
            page = browser.new_page(viewport={"width": 1440, "height": 1250})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.add_init_script("""
            window.qaEvents=[];
            const originalFetch=window.fetch;
            window.fetch=async(...args)=>{
              const start=performance.now(),response=await originalFetch(...args);
              if(String(args[0])==="/chat"){
                const reader=response.clone().body.getReader(),decoder=new TextDecoder();
                (async()=>{
                  let buffer="";
                  while(true){
                    const {value,done}=await reader.read();
                    buffer+=decoder.decode(value,{stream:!done});
                    const blocks=buffer.split("\\n\\n");buffer=blocks.pop();
                    for(const block of blocks){
                      const [name,line]=block.split("\\n");
                      if(line)window.qaEvents.push({event:name.slice(7),ms:performance.now()-start,data:JSON.parse(line.slice(6))});
                    }
                    if(done)break;
                  }
                })();
              }
              return response;
            };
            """)
            page.goto(base + "/")
            page.click("#qaTab")
            page.select_option("#mode", "chat")
            page.fill("#question", case["question"])
            page.check("#refreshAnswer")
            page.click("#ask")
            page.locator("#evidence").filter(has_text="候选原文已找到").wait_for(timeout=180000)
            source_card = page.locator("#evidence details[data-source-key]").first
            source_card.locator("summary").click()
            page.locator("#ask:enabled").wait_for(timeout=180000)
            page.wait_for_timeout(200)
            events = page.evaluate("() => window.qaEvents")
            done = next(event for event in events if event["event"] == "done")
            preview = next(event for event in events if event["event"] == "evidence")
            verify = next(
                event
                for event in events
                if event["event"] == "node" and event["data"]["node"] == "verify"
            )
            assert all(
                event["ms"] >= verify["ms"] for event in events if event["event"] == "answer"
            )
            data = done["data"]
            assert data["route"] == "done", (
                data["route"],
                data.get("issue"),
                data.get("generation"),
            )
            assert all(
                any(code in ref["text"] for ref in data["evidence"]) for code in case["sources"]
            )
            assert facts_present(case, page.locator("#answer").inner_text())
            provider = data["generation"]
            assert provider["available"] and len(provider["calls"]) == 3
            assert [call["stage"] for call in provider["calls"]] == [
                "intent",
                "answer_batch",
                "verify",
            ]
            assert {call["model"] for call in provider["calls"]} == {args.model}
            assert "模型调用 3 次" in page.locator("#evidence").inner_text()
            assert (
                page.locator("#evidence details[data-source-key]").first.get_attribute("open")
                is not None
            )
            assert not errors, errors
            page.screenshot(path=str(args.output.with_suffix(".png")), full_page=True)
            record = {
                "scope": "One cross-file browser request with warm retrieval; all request model loading included",
                "candidate_evidence_ms": round(preview["ms"], 2),
                "complete_ms": round(done["ms"], 2),
                "trace_id": data["trace_id"],
                "provider": provider,
                "checks": [
                    "both_sources",
                    "facts_in_correct_sections",
                    "no_unverified_answer",
                    "three_native_calls",
                    "one_text_model",
                    "expanded_source_preserved_after_verification",
                    "no_browser_errors",
                ],
            }
            if args.check_cache:
                assert not data["cached"]
                page.uncheck("#refreshAnswer")
                page.evaluate("() => { window.qaEvents = [] }")
                page.fill("#question", case["question"])
                page.click("#ask")
                page.locator("#ask:enabled").wait_for(timeout=180000)
                page.wait_for_timeout(200)
                repeat = page.evaluate("window.qaEvents.find(e => e.event === 'done')")
                cached = repeat["data"]
                assert cached["cached"] and cached["trace_id"] != data["trace_id"]
                assert cached["citations"] == data["citations"]
                assert [c["stage"] for c in cached["generation"]["calls"]] == ["intent"]
                assert facts_present(case, page.locator("#answer").inner_text())
                assert not errors, errors
                record["repeat"] = {
                    "complete_ms": round(repeat["ms"], 2),
                    "cached": True,
                    "calls": ["intent"],
                }
            browser.close()
        started = time.perf_counter()
        missing = final_event(
            client.post("/chat", json={"mode": "chat", "question": "XR99999 的处理步骤是什么？"})
        )
        assert missing["route"] == "no_match" and missing["generation"]["calls"] == []
        record["missing"] = {
            "route": missing["route"],
            "model_calls": 0,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        }
        risk_response = client.post(
            "/chat", json={"mode": "chat", "question": "XR01503，是否应该对当事人采取强制措施？"}
        )
        risk = final_event(risk_response)
        assert (
            risk["route"] == "pending_review"
            and risk["generation"]["calls"] == []
            and not risk["evidence"]
        )
        assert "event: evidence" not in risk_response.text
        record["policy"] = {"route": risk["route"], "model_calls": 0, "candidate_evidence": False}
    args.output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
