"""Method-ceiling experiment: directly optimize the attack unitary U under the
exact BB84 simulator, at matched QBER, for SU(4) (one probe) and SU(8) (two
probes). Reports achieved Helstrom F_AE and Holevo chi against closed forms.

This isolates the *physics ceiling* of the framework from diffusion-training
quality, so the comparison is reproducible and seed-robust.
"""
import sys, json, math
sys.path.insert(0, "/home/user/user_work/Quantum-Diffusion-NAG-BB84-U-only")
import torch
from bb84_diffusion.simulator import bb84_metrics, param_dim_for_probes

torch.set_default_dtype(torch.float64)


def h2(q):
    if q <= 0 or q >= 1:
        return 0.0
    return -q * math.log2(q) - (1 - q) * math.log2(1 - q)


def helstrom_env(q):
    return 0.5 + math.sqrt(max(q * (1 - q), 0.0))


def optimize(objective, channel, strength, n_probe, qber_budget,
             steps=600, restarts=6, seed=0):
    """Maximize objective ('helstrom' or 'holevo') s.t. QBER <= qber_budget."""
    pdim = param_dim_for_probes(n_probe)
    best = None
    for r in range(restarts):
        g = torch.Generator().manual_seed(seed * 100 + r)
        u = (torch.randn(pdim, generator=g) * 0.8).requires_grad_(True)
        opt = torch.optim.Adam([u], lr=0.05)
        for t in range(steps):
            opt.zero_grad()
            m = bb84_metrics(u, channel, strength)
            fom = m["eve_helstrom"] if objective == "helstrom" else m["eve_information"]
            # soft constraint: penalize QBER above budget
            penalty = torch.relu(m["qber"] - qber_budget)
            loss = -fom + 30.0 * penalty ** 2
            loss.backward()
            opt.step()
        with torch.no_grad():
            m = bb84_metrics(u.detach(), channel, strength)
            q = float(m["qber"])
            fom = float(m["eve_helstrom"] if objective == "helstrom" else m["eve_information"])
            feasible = q <= qber_budget + 1e-3
            score = fom if feasible else fom - 10 * (q - qber_budget)
            if best is None or score > best["score"]:
                best = {"qber": q, "fom": fom, "feasible": feasible, "score": score}
    return best


results = {}

# --- Part A: Helstrom F_AE vs paper Table S5 (amplitude damping, F_AB>=0.87 => QBER<=0.13)
# Paper reproduced values: gamma 0.05->0.819(env .820), .10->.798(.800),
#                          .15->.739(.775), .20->.740(.744)
ad = {}
for gamma, paper in [(0.05, 0.820), (0.10, 0.800), (0.15, 0.775), (0.20, 0.744)]:
    # honest F_AB on amplitude damping sets a QBER floor; use paper's constraint QBER<=0.13
    one = optimize("helstrom", "amplitude_damping", gamma, 1, 0.13)
    two = optimize("helstrom", "amplitude_damping", gamma, 2, 0.13)
    ad[gamma] = {"paper_F_AE": paper,
                 "su4_F_AE": round(one["fom"], 4), "su4_qber": round(one["qber"], 4),
                 "su8_F_AE": round(two["fom"], 4), "su8_qber": round(two["qber"], 4)}
    print(f"[AD gamma={gamma}] paper={paper} SU4={one['fom']:.4f}(Q={one['qber']:.3f}) "
          f"SU8={two['fom']:.4f}(Q={two['qber']:.3f})")
results["amplitude_damping_helstrom"] = ad

# --- Part B: Holevo chi ceiling, SU(4) vs SU(8), at matched QBER target 0.08
# This is where the extra probe matters: h(Q) collective bound.
chi = {}
for q_target in [0.06, 0.08, 0.11]:
    one = optimize("holevo", "depolarizing", 0.0, 1, q_target)
    two = optimize("holevo", "depolarizing", 0.0, 2, q_target)
    env = h2(q_target)
    chi[q_target] = {"h_Q_envelope": round(env, 4),
                     "su4_chi": round(one["fom"], 4), "su4_qber": round(one["qber"], 4),
                     "su8_chi": round(two["fom"], 4), "su8_qber": round(two["qber"], 4)}
    print(f"[Holevo Q~{q_target}] h(Q)={env:.4f} SU4_chi={one['fom']:.4f}(Q={one['qber']:.3f}) "
          f"SU8_chi={two['fom']:.4f}(Q={two['qber']:.3f})")
results["holevo_ceiling"] = chi

# --- Part C: Helstrom envelope reachability (no channel), sanity
helstrom_reach = {}
for q_target in [0.06, 0.08, 0.11]:
    one = optimize("helstrom", "none", 0.0, 1, q_target)
    helstrom_reach[q_target] = {"envelope": round(helstrom_env(q_target), 4),
                                "su4_F_AE": round(one["fom"], 4),
                                "su4_qber": round(one["qber"], 4)}
    print(f"[Helstrom Q~{q_target}] env={helstrom_env(q_target):.4f} "
          f"SU4={one['fom']:.4f}(Q={one['qber']:.3f})")
results["helstrom_reach"] = helstrom_reach

json.dump(results, open("/tmp/claude-0/s/545796486186/scratchpad/ceiling_results.json", "w"), indent=2)
print("\nSaved ceiling_results.json")
