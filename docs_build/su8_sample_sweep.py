"""Guided-sampling sweep for the trained SU(8) models. Generates attacks across
channels/targets, scores them exactly, and reports achieved chi/F_AE vs the
closed-form ceilings. Writes runs/su8_full/sweep_summary.json."""
import sys, json, math
sys.path.insert(0, "/home/user/user_work/Quantum-Diffusion-NAG-BB84-U-only")
import torch
from bb84_diffusion.diffusion import UOnlyDiffusion
from bb84_diffusion.models import BB84UDenoiser, FrozenBB84Predictor, attack_condition
from bb84_diffusion.simulator import CHANNEL_TYPES, bb84_metrics

diff_ckpt, gnn_ckpt = sys.argv[1], sys.argv[2]
device = torch.device("cpu")

payload = torch.load(diff_ckpt, map_location=device, weights_only=False)
model = BB84UDenoiser(**payload["model_config"]).to(device)
model.load_state_dict(payload["model_state_dict"]); model.eval()
diffusion = UOnlyDiffusion(**payload["diffusion_config"]).to(device)
predictor = FrozenBB84Predictor(gnn_ckpt, device)
print("Loaded SU(8) models; attack group param_dim =", payload["model_config"].get("param_dim"))

def h2(q): return 0.0 if q<=0 or q>=1 else -q*math.log2(q)-(1-q)*math.log2(1-q)
def henv(q): return 0.5+math.sqrt(max(q*(1-q),0))

torch.manual_seed(0)
N = 128
configs = [
    ("none", 0.0, 0.11, 0.60),
    ("depolarizing", 0.02, 0.11, 0.60),
    ("depolarizing", 0.05, 0.11, 0.60),
    ("amplitude_damping", 0.05, 0.11, 0.60),
]
summary = []
for ch, s, max_q, target_chi in configs:
    cid = torch.full((N,), CHANNEL_TYPES.index(ch), dtype=torch.long)
    cs = torch.full((N,), s)
    cond = attack_condition(torch.full((N,), max_q*0.7),
                            torch.full((N,), target_chi), cid, cs)
    cand, _ = diffusion.sample(model, cond, cid, cs, predictor=predictor,
                               cfg_scale=1.5, predictor_guidance_scale=0.05,
                               max_qber=max_q, qber_penalty=20.0)
    m = bb84_metrics(cand, ch, cs)
    feas = m["qber"] <= max_q + 1e-6
    # best feasible by chi, else best by score
    score = m["eve_information"] - 20.0*torch.relu(m["qber"]-max_q)**2
    idx = int(score.argmax())
    q = float(m["qber"][idx]); chi = float(m["eve_information"][idx]); fae = float(m["eve_helstrom"][idx])
    nfeas = int(feas.sum())
    # best feasible specifically
    row = {"channel": ch, "strength": s, "max_qber": max_q,
           "selected_qber": round(q,4), "selected_chi": round(chi,4),
           "selected_F_AE": round(fae,4),
           "h(Q)_at_selected": round(h2(q),4),
           "chi_pct_of_hQ": round(chi/max(h2(q),1e-9)*100,1),
           "helstrom_env_at_selected": round(henv(q),4),
           "n_feasible_of_128": nfeas}
    if feas.any():
        fi = int(torch.where(feas, m["eve_information"], torch.full_like(m["eve_information"],-1)).argmax())
        row["best_feasible_qber"] = round(float(m["qber"][fi]),4)
        row["best_feasible_chi"] = round(float(m["eve_information"][fi]),4)
        row["best_feasible_chi_pct_hQ"] = round(float(m["eve_information"][fi])/max(h2(float(m["qber"][fi])),1e-9)*100,1)
    summary.append(row)
    print(f"[{ch} s={s}] sel Q={q:.3f} chi={chi:.3f} ({row['chi_pct_of_hQ']}% of h(Q)) "
          f"F_AE={fae:.3f} | feasible {nfeas}/128")

out = "runs/su8_full/sweep_summary.json"
json.dump(summary, open(out,"w"), indent=2)
print("Saved", out)
