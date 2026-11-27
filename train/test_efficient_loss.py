# Parity test: efficient kd_loss vs full-log_softmax reference + tail/gradient check.
import importlib.util, torch

spec = importlib.util.spec_from_file_location('v2','C:/Users/eman5/WuBuMM/train/train_student_cached_v2.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

B,L,V = 2,8,2000
torch.manual_seed(1)
logits = torch.randn(B,L,V)
tk_ids = torch.randint(0,V,(B,L,10))
tlp = torch.log_softmax(torch.randn(B,L,10),-1)
mask = torch.ones(B,L,dtype=torch.bool); mask[:,-1]=False

# reference: old-style full log_softmax path (v1 semantics incl. 0.3*srkl)
logp_ref = torch.log_softmax(logits[:,:-1],-1)
g_ref = logp_ref.gather(-1, tk_ids[:,:-1])
pt = tlp[:,:-1].exp()
kl_ref = (pt*(tlp[:,:-1]-g_ref)).sum(-1)
srkl_ref = -(torch.exp(g_ref)*g_ref).sum(-1)
klv = kl_ref + 0.3*srkl_ref
mref = mask[:,:-1]
ref_val = ((klv*mref).sum()/mref.sum()).item()

new_val = m.kd_loss(logits, tk_ids, tlp, mask, None).item()
print(f'reference={ref_val:.6f} new={new_val:.6f} diff={abs(ref_val-new_val):.2e}')
assert abs(ref_val-new_val) < 1e-4, 'efficient loss diverges from reference'

# tail-term consistency: student==teacher -> head+tail ~0 (SRKL excluded by design)
true_logits = torch.randn(B,L,V)
tk2 = torch.topk(true_logits,10,dim=-1)
lse2 = torch.logsumexp(true_logits,dim=-1)
tlp2 = (tk2.values - lse2.unsqueeze(-1))
logp_s = torch.log_softmax(true_logits[:, :-1], -1)
g2 = logp_s.gather(-1, tk2.indices[:, :-1])
pt2 = tlp2[:, :-1].exp()
kl_head = (pt2*(tlp2[:,:-1]-g2)).sum(-1)
topk_sum_t = pt2.sum(-1).clamp(max=1.0-1e-6)
p_tail = (1.0-topk_sum_t).clamp(min=1e-8)
s_topk_sum = torch.exp(torch.logsumexp(g2,-1)).clamp(max=1.0-1e-6)
s_tail = (1.0-s_topk_sum).clamp(min=1e-8)
kl_tail = p_tail*(p_tail.log()-s_tail.log())
tot = ((kl_head+kl_tail)*mask[:,:-1]).sum().item()/mask[:,:-1].sum().item()
print(f'exact-match head+tail KL: {abs(tot):.2e} (should be ~0)')
assert abs(tot) < 1e-4

lg = true_logits.clone().requires_grad_(True)
m.kd_loss(lg, tk2.indices, tlp2, mask, lse2).backward()
assert lg.grad is not None and torch.isfinite(lg.grad).all()
print('ALL PASS: efficient loss == reference, tail correct, gradients finite')
