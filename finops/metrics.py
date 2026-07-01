"""Efficiency metrics — the numbers that actually drive GPU cost.

Key teaching point (deck §5): nvidia-smi "GPU-Util %" is a *time-active* clock,
not an efficiency metric. A GPU can read 100% util while its MFU is ~20% — you
are paying the full GPU-hour for a fraction of the FLOPs you rented.
"""
from __future__ import annotations


def compute_mfu(achieved_tflops: float, peak_tflops: float) -> float:
    """Model FLOPs Utilization = achieved / peak (clamped to 0..1).

    Good training MFU is ~0.35-0.45; >0.50 is excellent. Returns 0 if peak<=0.
    """
    if peak_tflops <= 0:
        return 0.0
    return max(0.0, min(1.0, achieved_tflops / peak_tflops))


def compute_mbu(achieved_bw_tbs: float, peak_bw_tbs: float) -> float:
    """Model Bandwidth Utilization = achieved HBM BW / peak BW (clamped 0..1).

    The right metric for memory-bound decode; target ~0.60 on H100-80GB batch-1.
    """
    if peak_bw_tbs <= 0:
        return 0.0
    return max(0.0, min(1.0, achieved_bw_tbs / peak_bw_tbs))


def right_size_by_mbu(gpu_type: str, mbu: float, cat: dict) -> tuple[str, float]:
    """For a GPU with low MBU, suggest a more cost-effective replacement.
    
    Returns: (replacement_gpu_type, savings_percent)
    Only recommends upgrades (lower to higher MBU) or cost-saving replacements.
    Target MBU < 0.6 is memory-bound (typical from H100 batch-1)
    """
    if mbu >= 0.6:
        return gpu_type, 0.0
        
    current = cat.get(gpu_type, {})
    current_hbm = float(current.get("hbm_gb", 0))
    current_bw = float(current.get("peak_bw_tbs", 0))
    current_cost = float(current.get("on_demand_hr", 0)) * 24 * 30  # monthly cost per GPU
    current_num_gpus = float(current.get("num_gpus", 1))
    
    # Find better options: better MBU (more bandwidth) AND cheaper
    candidates = []
    for gpu_name, gpu_info in cat.items():
        if gpu_name == gpu_type:
            continue
            
        gpu_bw = float(gpu_info.get("peak_bw_tbs", 0))
        gpu_hbm = float(gpu_info.get("hbm_gb", 0))
        gpu_cost = float(gpu_info.get("on_demand_hr", 0)) * 24 * 30
        gpu_num_gpus = float(gpu_info.get("num_gpus", 1))
        
        # We want better bandwidth (higher peak_bw_tbs) for memory-bound workloads
        if gpu_bw > current_bw:
            # Check if it's actually cheaper per GPU (considering num_gpus might differ)
            # For fairness, compare cost per GPU (not total job cost)
            cost_per_gpu_current = current_cost / current_num_gpus if current_num_gpus else current_cost
            cost_per_gpu_candidate = gpu_cost / gpu_num_gpus if gpu_num_gpus else gpu_cost
            
            if cost_per_gpu_candidate < cost_per_gpu_current:
                candidates.append({
                    "gpu_type": gpu_name,
                    "bw": gpu_bw,
                    "cost_per_gpu": cost_per_gpu_candidate,
                })
    
    if not candidates:
        return gpu_type, 0.0
        
    # Sort by cost_per_gpu, then by bandwidth (better one wins)
    candidates.sort(key=lambda x: (x["cost_per_gpu"], x["bw"]))
    best = candidates[0]
    
    # Calculate savings percentage
    savings_pct = (1.0 - best["cost_per_gpu"] / (current_cost / current_num_gpus if current_num_gpus else current_cost)) * 100 if (current_cost / current_num_gpus if current_num_gpus else current_cost) > 0 else 0.0
    
    return best["gpu_type"], round(savings_pct, 1)


def arithmetic_intensity(flops: float, bytes_moved: float) -> float:
    """FLOP / byte for a workload (the x-axis of the roofline model)."""
    if bytes_moved <= 0:
        return 0.0
    return flops / bytes_moved


def roofline_regime(intensity: float, ridge_point: float) -> str:
    """Below the ridge point a workload is memory-bound; at/above it is compute-bound.

    H100 ridge ~295 FLOP/byte (BF16). LLM decode (~1-2) is memory-bound; prefill
    (~455) is compute-bound — which is *why* prefill/decode disaggregation pays off.
    """
    return "compute-bound" if intensity >= ridge_point else "memory-bound"


def flag_util_lies(rows, util_threshold: float = 0.90, mfu_threshold: float = 0.30):
    """Return the rows where GPU-Util is high but MFU is low — money leaking.

    `rows` is an iterable of dicts each having 'gpu_util_pct' (0-100) and 'mfu' (0-1).
    These are GPUs you are billed full-rate for while they do little real compute.
    """
    out = []
    for r in rows:
        util = float(r.get("gpu_util_pct", 0)) / 100.0
        mfu = float(r.get("mfu", 0))
        if util >= util_threshold and mfu < mfu_threshold:
            out.append(r)
    return out


def idle_waste_usd(idle_hours: float, on_demand_hr: float) -> float:
    """Dollars burned by a GPU left running idle (training done, instance up)."""
    return max(0.0, idle_hours) * max(0.0, on_demand_hr)
