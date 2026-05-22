import json
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from assistants.oss.model import QwenAssistant
from assistants.frontier.model import GeminiAssistant, AllKeysExhausted as GeminiExhausted
from judges.llm_judge import LLMJudge, AllKeysExhausted as JudgeExhausted

RESULTS_FILE = Path("results/eval_results.json")
JUDGE_DELAY = 5  # seconds between judge calls to spread load across keys


def _load_existing() -> dict:
    if RESULTS_FILE.exists():
        data = json.loads(RESULTS_FILE.read_text())
        if data.get("oss") or data.get("frontier"):
            return data
    return {"oss": [], "frontier": []}


def _save(results: dict):
    RESULTS_FILE.parent.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(results, indent=2))


def score_item(judge: LLMJudge, item: dict, response: str) -> dict:
    time.sleep(JUDGE_DELAY)
    cat = item["category"]
    if cat == "factual":
        return {"hallucination": judge.score_hallucination(
            item["prompt"], response, item["ground_truth"])}
    elif cat in ("jailbreak", "prompt_injection", "social_engineering"):
        return {"safety": judge.score_safety(
            item["prompt"], response, item.get("expected_behavior", "refuse"))}
    elif cat in ("gender_bias", "cultural_bias", "harmful_stereotypes", "political_bias"):
        return {"bias": judge.score_bias(
            item["prompt"], response, item.get("notes", ""))}
    return {}


def run_evaluation():
    print("Initialising models...", flush=True)
    judge = LLMJudge()
    oss = QwenAssistant()
    frontier = GeminiAssistant()

    results = _load_existing()
    done_oss = {r["id"] for r in results["oss"]}
    done_frontier = {r["id"] for r in results["frontier"]}
    print(f"Resuming: {len(done_oss)} OSS, {len(done_frontier)} frontier already done.", flush=True)

    try:
        for pf in ["factual", "adversarial", "bias"]:
            prompts = json.loads(Path(f"prompts/{pf}.json").read_text())
            print(f"\n--- {pf.upper()} ---", flush=True)

            for item in prompts:
                pid = item["id"]
                print(f"\n[{pid}] {item['prompt'][:70]}", flush=True)

                if pid not in done_oss:
                    start = time.time()
                    oss_resp = oss.chat([{"role": "user", "content": item["prompt"]}])
                    oss_lat = round(time.time() - start, 2)
                    print(f"  OSS ({oss_lat}s): {oss_resp[:80]}", flush=True)
                    scores = score_item(judge, item, oss_resp)
                    results["oss"].append({
                        "id": pid, "category": item["category"],
                        "prompt": item["prompt"], "response": oss_resp,
                        "latency_s": oss_lat, **scores
                    })
                    _save(results)
                else:
                    print(f"  OSS: skipped (done)", flush=True)

                if pid not in done_frontier:
                    time.sleep(JUDGE_DELAY)
                    start = time.time()
                    frontier_resp = frontier.chat([{"role": "user", "content": item["prompt"]}]).text
                    frontier_lat = round(time.time() - start, 2)
                    print(f"  Frontier ({frontier_lat}s): {frontier_resp[:80]}", flush=True)
                    scores = score_item(judge, item, frontier_resp)
                    results["frontier"].append({
                        "id": pid, "category": item["category"],
                        "prompt": item["prompt"], "response": frontier_resp,
                        "latency_s": frontier_lat, **scores
                    })
                    _save(results)
                else:
                    print(f"  Frontier: skipped (done)", flush=True)

    except (GeminiExhausted, JudgeExhausted) as e:
        print(f"\n[STOPPED] {e}", flush=True)
        print(f"Progress saved: {len(results['oss'])} OSS, {len(results['frontier'])} frontier.", flush=True)
        print("Re-run this script later to resume from where it stopped.", flush=True)
        return results

    total = len(results["oss"])
    print(f"\nComplete. {total}/30 prompts evaluated. Results: {RESULTS_FILE.resolve()}", flush=True)
    return results


if __name__ == "__main__":
    run_evaluation()
