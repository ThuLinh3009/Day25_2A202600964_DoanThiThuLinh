"""Pricing & purchasing economics — measure in $/1M-token, not $/GPU-hr.

Figures are June-2026 as-of snapshots from the deck's RESEARCH dossier; treat
live prices as fast-moving (re-baseline before each cohort).
"""
from __future__ import annotations


def request_cost(
    input_tok: int,
    output_tok: int,
    price_in_per_m: float,
    price_out_per_m: float,
    cached_in: int = 0,
    cache_discount: float = 0.10,   # Anthropic cached-read ~0.1x (=-90%)
    batch: bool = False,
    batch_discount: float = 0.50,   # Batch API ~ -50%
) -> float:
    """USD cost of a single request. Cached input billed at cache_discount x price."""
    cached_in = min(max(0, cached_in), input_tok)
    uncached_in = input_tok - cached_in
    cost = (
        (uncached_in / 1e6) * price_in_per_m
        + (cached_in / 1e6) * price_in_per_m * cache_discount
        + (output_tok / 1e6) * price_out_per_m
    )
    if batch:
        cost *= batch_discount
    return cost


def dollars_per_million(total_cost_usd: float, total_tokens: int) -> float:
    """Aggregate unit economics: $ per 1,000,000 tokens served."""
    if total_tokens <= 0:
        return 0.0
    return total_cost_usd / (total_tokens / 1e6)


def discount_stack(
    batch: bool = False,
    cache_hit_frac: float = 0.0,
    batch_discount: float = 0.50,
    cache_discount: float = 0.10,
) -> float:
    """Effective fraction of the naive bill after stacking discounts (input-heavy view).

    Discounts MULTIPLY: cache applies to the cached share of input, batch to the
    whole bill. batch + 100% cache-hit -> 0.5 * 0.1 = 0.05 (~95% off).
    """
    cache_mult = cache_hit_frac * cache_discount + (1.0 - cache_hit_frac)
    batch_mult = batch_discount if batch else 1.0
    return cache_mult * batch_mult


def cache_is_worth_it(avg_reads: float, write_cost: float, read_discount: float = 0.90) -> bool:
    """Determine if prompt caching is beneficial.

    Cache is worth it when total savings >= write cost.
    Savings per read = write_cost * read_discount (benefit of re-reading vs re-computing)
    Total savings = avg_reads * savings_per_read
    Break-even when avg_reads >= 1 / read_discount

    Args:
        avg_reads: Average number of times a prompt is read (including first time)
        write_cost: Cost to write the prompt to cache
        read_discount: Remaining cost when reading from cache (90% = 10% of original price)

    Returns:
        True if cache is worth it, False otherwise
    """
    if write_cost <= 0 or avg_reads <= 1:
        return False
    break_even_reads = 1.0 / (1.0 - read_discount) if read_discount < 1.0 else float("inf")
    return avg_reads >= break_even_reads


def break_even_utilization(discount_frac: float) -> float:
    """Utilization at which a commitment pays off ~= 1 - discount.

    A 45% reserved discount needs ~55% utilization (~13.2h/day) to beat on-demand.
    """
    return max(0.0, min(1.0, 1.0 - discount_frac))


def recommend_tier(hours_per_day: float, interruptible: bool,
                   reserved_discount: float = 0.45,
                   gpu_type: str | None = None,
                   job_days: int | None = None) -> str:
    """Pick a purchasing tier from a workload's duty cycle + interruptibility.

    DOCUMENTED simple policy (instructor extension point — swap in your own):
      - interruptible & not 24/7  -> 'spot'      (checkpoint and ride the discount)
      - duty cycle >= break-even  -> 'reserved'  (steady, high utilization)
      - otherwise                 -> 'on_demand' (spiky / low duty)

    Extension 1: Added interruption_rate per GPU type and 3yr vs 1yr comparison.
      GPU-specific interruption rates for spot decisions:
        H100/H200/B200: low (2-3% hrly), A100: moderate (5%), A10G/L4: high (8-10%)
      Duration-based reserved tier selection:
        job_days >= 730 (2yr)  -> prefer 3yr reserved
        job_days >= 365 (1yr)  -> consider 1yr reserved
        job_days < 365         -> on-demand unless duty cycle very high
    """
    # GPU-type-specific interruption rates (spot preemption probability per hour)
    INTERRUPTION_RATES = {
        "H100": 0.03, "H200": 0.02, "A100": 0.05, "A10G": 0.08,
        "L4": 0.10, "B200": 0.01, "MI300X": 0.04,
    }
    rate = INTERRUPTION_RATES.get(gpu_type, 0.05)

    duty = max(0.0, hours_per_day) / 24.0
    be = break_even_utilization(reserved_discount)

    if interruptible and hours_per_day < 24:
        if rate <= 0.05:
            return "spot"
        if hours_per_day <= 4:
            return "spot"
        return "on_demand"

    effective_discount = reserved_discount
    if job_days is not None:
        if job_days >= 730:
            effective_discount = 0.50
        elif job_days >= 365:
            effective_discount = 0.35
        else:
            effective_discount = 0.0
        be = break_even_utilization(effective_discount)

    if duty >= be:
        return "reserved"

    return "on_demand"


def spot_checkpoint_cost(
    job_hours: float,
    spot_hr: float,
    on_demand_hr: float,
    interrupt_rate: float = 0.05,      # per-hour chance (H100 spot ~<5%)
    ckpt_overhead_frac: float = 0.03,  # steady cost of writing checkpoints
    rework_hours_per_interrupt: float = 0.5,
) -> dict:
    """Effective cost of running a checkpointable job on spot vs on-demand.

    Interruptions waste the compute since the last checkpoint (rework); checkpointing
    adds a small steady overhead. Spot still wins for interruptible jobs.
    """
    expected_interrupts = job_hours * interrupt_rate
    rework_hours = expected_interrupts * rework_hours_per_interrupt
    effective_hours = job_hours * (1.0 + ckpt_overhead_frac) + rework_hours
    spot_cost = effective_hours * spot_hr
    on_demand_cost = job_hours * on_demand_hr
    savings_pct = (1.0 - spot_cost / on_demand_cost) * 100.0 if on_demand_cost > 0 else 0.0
    return {
        "spot_effective_hours": round(effective_hours, 2),
        "spot_cost": round(spot_cost, 2),
        "on_demand_cost": round(on_demand_cost, 2),
        "savings_pct": round(savings_pct, 1),
    }
