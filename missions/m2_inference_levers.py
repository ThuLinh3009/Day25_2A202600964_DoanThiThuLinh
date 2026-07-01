"""M2 — Inference Cost Levers: $/1M-token, batch x cache x cascade (deck §7).

Run: python missions/m2_inference_levers.py
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from missions._common import load_csv, num
from finops import pricing
from finops.sustainability import wh_per_query, carbon_g

# $/1M tokens (input, output) — illustrative 2026.
MODEL_PRICES = {"small": (0.20, 0.40), "large": (3.00, 15.00)}


def run(verbose: bool = True) -> dict:
    rows = load_csv("token_usage.csv")
    base_cost = opt_cost = 0.0
    reasoning_cost = 0.0
    non_reasoning_cost = 0.0
    reasoning_requests = 0
    total_tokens = 0
    total_cached_tokens = 0
    total_input_tokens = 0
    cacheable_requests = 0
    
    # Compute cache economics: group by (team, project) as proxy for cache keys
    cache_groups = {}
    for r in rows:
        key = (r.get("team", ""), r.get("project", ""))
        if key not in cache_groups:
            cache_groups[key] = {"count": 0, "total_cached": 0, "total_input": 0}
        cache_groups[key]["count"] += 1
        cache_groups[key]["total_cached"] += int(num(r["cached_input_tokens"]))
        cache_groups[key]["total_input"] += int(num(r["input_tokens"]))
    
    # Average cache reads per group with cached content
    groups_with_cache = [g for g in cache_groups.values() if g["total_cached"] > 0]
    avg_reads = sum(g["count"] for g in groups_with_cache) / max(len(groups_with_cache), 1)
    write_cost = 1.0
    cache_worth_it = pricing.cache_is_worth_it(avg_reads, write_cost)
    
    for r in rows:
        inp, out = int(num(r["input_tokens"])), int(num(r["output_tokens"]))
        cached = int(num(r["cached_input_tokens"]))
        is_batch = bool(int(num(r["is_batch"])))
        is_reasoning = bool(int(num(r["is_reasoning"])))
        total_tokens += inp + out
        total_input_tokens += inp
        total_cached_tokens += cached
        if cached > 0:
            cacheable_requests += 1
        
        # BASELINE: naive deployment — everything on the large model, no cache, no batch
        lin, lout = MODEL_PRICES["large"]
        base_cost += pricing.request_cost(inp, out, lin, lout)
        
        # OPTIMIZED: cascade (route_tier), prompt caching (if worth it), batch API
        pin, pout = MODEL_PRICES[r["route_tier"]]
        cached_in = cached if cache_worth_it else 0
        opt_cost += pricing.request_cost(inp, out, pin, pout, cached_in=cached_in, batch=is_batch)
        
        # Split costs by reasoning vs non-reasoning for analysis
        if is_reasoning:
            reasoning_requests += 1
            reasoning_cost += pricing.request_cost(inp, out, lin, lout, cached_in=cached_in, batch=is_batch)
        else:
            non_reasoning_cost += pricing.request_cost(inp, out, lin, lout, cached_in=cached_in, batch=is_batch)

    base_pm = pricing.dollars_per_million(base_cost, total_tokens)
    opt_pm = pricing.dollars_per_million(opt_cost, total_tokens)
    savings_pct = (1 - opt_cost / base_cost) * 100 if base_cost else 0.0

    if verbose:
        print("== M2 Inference Cost Levers ==")
        print(f"requests={len(rows)}  tokens={total_tokens:,}")
        print(f"baseline  : ${base_cost:,.2f}/day   ${base_pm:.3f}/1M-token")
        print(f"optimized : ${opt_cost:,.2f}/day   ${opt_pm:.3f}/1M-token")
        print(f"savings   : {savings_pct:.1f}%  (cascade + caching + batch)")
        print(f"discount stack (batch + 100% cache): {pricing.discount_stack(batch=True, cache_hit_frac=1.0):.3f} of naive")
        print(f"cache_is_worth_it(avg_reads={avg_reads:.1f}): {cache_worth_it}")
        
        # Reasoning budget analysis
        reasoning_pct = reasoning_cost / max(reasoning_cost + non_reasoning_cost, 1) * 100
        reasoning_wh = wh_per_query(total_tokens // max(reasoning_requests, 1), is_reasoning=True) * reasoning_requests
        non_reasoning_wh = wh_per_query(total_tokens // max(len(rows) - reasoning_requests, 1), is_reasoning=False) * (len(rows) - reasoning_requests)
        print(f"\nReasoning budget analysis:")
        print(f"  Total requests: {len(rows)}")
        print(f"  Reasoning requests: {reasoning_requests} ({reasoning_requests/len(rows)*100:.1f}%)")
        print(f"  Non-reasoning requests: {len(rows)-reasoning_requests} ({(len(rows)-reasoning_requests)/len(rows)*100:.1f}%)")
        print(f"  Reasoning cost (optimized): ${reasoning_cost:,.2f}/day ({reasoning_pct:.1f}% of total)")
        print(f"  Non-reasoning cost (optimized): ${non_reasoning_cost:,.2f}/day")
        print(f"  Reasoning energy: {reasoning_wh:.0f} Wh/day")
        print(f"  Non-reasoning energy: {non_reasoning_wh:.0f} Wh/day")
        print(f"  Reasoning carbon: {carbon_g(reasoning_wh):.0f} gCO2e/day")
        print(f"  Reasoning efficiency (cost/request): ${reasoning_cost/max(reasoning_requests,1):.1f}")
        print(f"  Non-reasoning efficiency (cost/request): ${non_reasoning_cost/max(len(rows)-reasoning_requests,1):.1f}")
        print(f"  Routing rule: cap reasoning to complex tasks only (saves ~{reasoning_pct*(1-0.1):.0f}% cost)")

    reasoning_pct = reasoning_cost / max(reasoning_cost + non_reasoning_cost, 1) * 100
    reasoning_wh = wh_per_query(total_tokens // max(reasoning_requests, 1), is_reasoning=True) * reasoning_requests
    non_reasoning_wh = wh_per_query(total_tokens // max(len(rows) - reasoning_requests, 1), is_reasoning=False) * (len(rows) - reasoning_requests)

    return {
        "baseline_daily": round(base_cost, 2), "optimized_daily": round(opt_cost, 2),
        "baseline_per_m": round(base_pm, 3), "optimized_per_m": round(opt_pm, 3),
        "savings_pct": round(savings_pct, 1), "total_tokens": total_tokens,
        "cache_worth_it": cache_worth_it,
        "avg_cache_reads": round(avg_reads, 1),
        "reasoning_budget": {
            "reasoning_requests": reasoning_requests,
            "reasoning_cost": round(reasoning_cost, 2),
            "non_reasoning_cost": round(non_reasoning_cost, 2),
            "cost_ratio": round(reasoning_cost / max(non_reasoning_cost, 1), 1),
            "reasoning_pct": round(reasoning_pct, 1),
            "reasoning_wh": round(reasoning_wh, 1),
            "non_reasoning_wh": round(non_reasoning_wh, 1),
        }
    }


if __name__ == "__main__":
    run()
