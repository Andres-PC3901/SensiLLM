"""SensiLLM: zero out the weights that change a language model's answers the least, without any training.

Sensitivity method:
    score of each weight = |weight| x activity of its input x sensitivity of its output
The lowest scores are set to zero. Gradients are used only to MEASURE sensitivity.

Menu:     SensiLLM.bat
Direct:   SensiLLM.bat --model models\\SmolLM2-135M --pct 10 [--save]
          SensiLLM.bat --model Qwen/Qwen2.5-0.5B --auto
"""
import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
TEXTS, MODELS, RESULTS = HERE / "texts", HERE / "models", HERE / "results"
TEST_SEGMENTS = [([.11, .27, .54, .73], 1), ([.39, .57, .70, .87], 1), ([.02, .32, .48, .80], 0)]
CALIBRATION = .06
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False


def layers_of(m):
    for path in ("model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers"):
        try:
            return m.get_submodule(path)
        except AttributeError:
            pass
    raise SystemExit("Unknown layer layout for this model.")


def is_matrix(x):
    return isinstance(x, nn.Linear) or type(x).__name__ == "Conv1D"


def check_fits(cfg):
    """Count parameters without loading the model and stop early if it does not fit on the GPU."""
    if DEVICE != "cuda":
        return
    from transformers import AutoModelForCausalLM
    with torch.device("meta"):
        total = sum(p.numel() for p in AutoModelForCausalLM.from_config(cfg).parameters())
    needed = total * (2 if total > 2e9 else 4) / 1e9 + 3          # weights + room to measure
    available = torch.cuda.get_device_properties(0).total_memory / 1e9
    if needed > available:
        raise SystemExit(f"This model has {total / 1e9:.1f} billion parameters and needs about "
                         f"{needed:.0f} GB; your GPU has {available:.0f}. Pick a smaller one.")


class SensiLLM:
    def __init__(self, name, min_agreement=95.0, tolerance=0):
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        self.name, self.min_agreement, self.tolerance = str(name), min_agreement, tolerance
        print(f"Loading {self.name} ...", flush=True)
        self.tok = AutoTokenizer.from_pretrained(self.name)
        cfg = AutoConfig.from_pretrained(self.name)
        self.original_dtype = getattr(cfg, "dtype", None) or getattr(cfg, "torch_dtype", None) or torch.float32
        if isinstance(self.original_dtype, str):
            self.original_dtype = getattr(torch, self.original_dtype)
        check_fits(cfg)
        self.m = AutoModelForCausalLM.from_pretrained(self.name, dtype=torch.float32).eval()
        self.total = sum(p.numel() for p in self.m.parameters())
        if self.total > 2e9:                                   # large models: half precision or they do not fit
            self.m = self.m.to(torch.bfloat16)
        self.m.to(DEVICE).requires_grad_(False)
        layers = layers_of(self.m)
        self.layers = layers
        self.mats = [x for layer in layers for _, x in layer.named_modules() if is_matrix(x)]
        self.originals = [x.weight.detach().to("cpu", copy=True) for x in self.mats]
        self._stats = None
        self._baseline = None
        self.pct = 0.0
        print(f"{self.total:,} parameters; {sum(o.numel() for o in self.originals):,} in the prunable "
              f"matrices of {len(layers)} layers. Device: {DEVICE}", flush=True)

    # ------------------------------------------------------------- text
    def files(self):
        out = sorted(TEXTS.glob("*.txt"))
        if not out:
            raise SystemExit("There are no .txt files in the texts folder.")
        return out

    def chunks(self, start, n):
        out = []
        for path in self.files():
            text = path.read_text(encoding="utf-8", errors="replace")
            j = int(len(text) * start)
            ids = self.tok.encode(text[j:j + 24000], add_special_tokens=False, verbose=False)
            rows = min(n, len(ids) // 129)
            if not rows:
                raise SystemExit(f"{path.name} is too short (use files of at least 100,000 characters).")
            out.append(torch.tensor(ids[:rows * 129], device=DEVICE).reshape(rows, 129))
        return out

    def segment(self, starts):
        b = [t for o in starts for t in self.chunks(o, 16)]
        k = len(self.files())
        return [torch.cat(b[i::k]) for i in range(k)]

    # ------------------------------------------------------------- measuring
    def questions(self, split):
        path = HERE / "questions.json"
        if not path.exists():
            return []
        out = []
        for task, prompt, a, b, sign in json.loads(path.read_text(encoding="utf-8"))[split]:
            a, b = self.tok.encode(a, add_special_tokens=False), self.tok.encode(b, add_special_tokens=False)
            if len(a) == 1 and len(b) == 1:
                out.append((task, self.tok.encode(prompt, add_special_tokens=False), a[0], b[0], sign))
        return out

    @torch.no_grad()
    def measure(self, blocks, split):
        losses, preds = [], []
        for block in blocks:
            total_sum, count = 0., 0
            for x in block.split(16):
                z = self.m(x[:, :-1], use_cache=False).logits
                for zz, y in zip(z.flatten(0, 1).split(512), x[:, 1:].flatten().split(512)):
                    total_sum += float(F.cross_entropy(zz.float(), y, reduction="sum"))
                    preds.append(zz.argmax(1))
                    count += len(y)
            losses.append(total_sum / count)
        hits = {}
        for task, ids, a, b, sign in self.questions(split):
            z = self.m(torch.tensor([ids], device=DEVICE), use_cache=False).logits[0, -1].float()
            hits[task] = hits.get(task, 0) + int(float(z[a] - z[b]) * sign > 0)
        return torch.tensor(losses), torch.cat(preds), hits

    def prepare(self):
        """Measure ONCE: the original model baseline and the score of every weight."""
        if self._stats is not None:
            return
        self.apply(0)
        t0 = time.time()
        print("Measuring the original model ...", flush=True)
        self._baseline = [self.measure(self.segment(start_at), split) for start_at, split in TEST_SEGMENTS]
        print("Measuring activity and sensitivity ...", flush=True)
        calib = self.chunks(CALIBRATION, 8)
        total_sum, times = {}, {}

        def activity(mod, args):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            total_sum[mod] = total_sum.get(mod, 0) + x.square().sum(0)
            times[mod] = times.get(mod, 0) + len(x)

        hooks = [x.register_forward_pre_hook(activity) for x in self.mats]
        with torch.no_grad():
            for z in calib:
                self.m(z[:, :-1], use_cache=False)
        for g in hooks:
            g.remove()
        used = [x for x in self.mats if x in total_sum]
        if len(used) != len(self.mats):
            raise SystemExit("This model has matrices that are not used when predicting; it is not supported.")
        rms = [(total_sum[x] / times[x]).sqrt().clamp_min(1e-10) for x in self.mats]

        torch.manual_seed(475)
        outputs = {}

        def keep(mod, args, y):
            outputs[mod] = y

        hooks = [x.register_forward_hook(keep) for x in self.mats]
        sens = [0] * len(self.mats)
        stride = 1 if self.m.get_output_embeddings().weight.shape[0] <= 60000 else 2
        embed = self.m.get_input_embeddings()
        for z in calib:
            with torch.enable_grad(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                x = embed(z[:, :-1]).detach().requires_grad_()
                logits = self.m(inputs_embeds=x, use_cache=False).logits[:, ::stride].flatten(0, 1).float()
                prob = logits.detach().softmax(-1)
                for j in range(3):
                    ids = torch.multinomial(prob, 1)
                    g = -prob.clone()
                    g.scatter_add_(1, ids, torch.ones_like(ids, dtype=torch.float))
                    dx = torch.autograd.grad(logits, [outputs[x] for x in self.mats], g, retain_graph=j < 2)
                    sens = [s + d.float().square().mean((0, 1)) for s, d in zip(sens, dx)]
            outputs.clear()
        for g in hooks:
            g.remove()
        sens = [s.clamp_min(1e-30).sqrt() for s in sens]
        self._stats = (rms, sens)
        print(f"Measurement done in {time.time() - t0:.0f} s.", flush=True)

    # ------------------------------------------------------------- pruning
    def score(self, i):
        rms, sens = self._stats
        x, w = self.mats[i], self.originals[i].to(DEVICE).float().abs()
        if type(x).__name__ == "Conv1D":                         # its weights are transposed
            return w * rms[i][:, None] * sens[i][None, :]
        return w * rms[i][None, :] * sens[i][:, None]

    @torch.no_grad()
    def apply(self, pct):
        """Zero pct % of all parameters (always starting from the original weights)."""
        if not pct:
            for x, o in zip(self.mats, self.originals):
                x.weight.copy_(o)
            self.pct = 0.0
            return 0.0
        self.prepare()
        k = int(pct / 100 * self.total) + 1
        maximum = sum(o.numel() for o in self.originals)
        if k >= maximum:
            raise SystemExit("That percentage is more than the matrices contain.")
        low, high = -80., 40.
        for _ in range(34):
            mid = (low + high) / 2
            n = sum(int((self.score(i) < 2. ** mid).sum()) for i in range(len(self.mats)))
            low, high = (mid, high) if n < k else (low, mid)
        pruned = 0
        for i, (x, o) in enumerate(zip(self.mats, self.originals)):
            drop = self.score(i) < 2. ** high
            pruned += int(drop.sum())
            x.weight.copy_(o.to(DEVICE).masked_fill(drop, 0))
        self.pct = 100 * pruned / self.total
        return self.pct

    def evaluate(self, pct):
        self.prepare()
        real = self.apply(pct)
        segments = []
        for (start_at, split), (p0, y0, a0) in zip(TEST_SEGMENTS, self._baseline):
            loss, y, a = self.measure(self.segment(start_at), split)
            rise = (loss / p0 - 1) * 100
            agreement = 100 * float((y == y0).float().mean())
            lost = sum(max(0, a0[t] - a[t]) for t in a0)
            passed = (agreement >= self.min_agreement and float(rise.max()) <= 1 and float(rise.mean()) <= .5
                    and lost <= self.tolerance)
            segments.append(dict(agreement=agreement, loss_rise=float(rise.mean()), hits=a, originals=a0,
                               lost=lost, passed=bool(passed)))
        res = dict(model=Path(self.name).name, pct=real, min_agreement=self.min_agreement, tolerance=self.tolerance,
                   segments=segments, passed=all(t['passed'] for t in segments))
        print(f"\nPruned {real:.2f} % of the model:")
        for j, t in enumerate(segments, 1):
            print(f"  segment {j}: agreement {t['agreement']:.2f} %   loss {t['loss_rise']:+.3f} %   "
                  f"questions lost {t['lost']}   {'ok' if t['passed'] else 'FAILS'}")
        print("  => PASS" if res['passed'] else "  => FAIL", flush=True)
        RESULTS.mkdir(exist_ok=True)
        with open(RESULTS / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
        return res

    def find_maximum(self):
        low, high = 0., 40.
        while high - low > 1:
            mid = math.floor((low + high) / 2 * 2) / 2
            if self.evaluate(mid)['passed']:
                low = mid
            else:
                high = mid
        print(f"\nMaximum found: {low:g} %")
        if low:
            self.apply(low)
        else:
            self.apply(0)
        return low

    def save(self):
        if not self.pct:
            print("Prune a percentage first.")
            return
        target = MODELS / f"{Path(self.name).name}-pruned-{self.pct:.1f}"
        dtype = next(self.m.parameters()).dtype
        if self.original_dtype == torch.bfloat16 and dtype == torch.float32:
            self.m.to(torch.bfloat16)                            # same values as the original
        self.m.save_pretrained(target)
        self.tok.save_pretrained(target)
        self.m.to(dtype)
        print(f"Saved to {target}\nIt is a normal Hugging Face model with the pruned weights set to zero.")

    @torch.no_grad()
    def generate(self, prompt):
        ids = self.tok(prompt, return_tensors="pt").input_ids.to(DEVICE)
        current = self.pct
        out = self.m.generate(ids, max_new_tokens=60, do_sample=False, pad_token_id=self.tok.eos_token_id)
        pruned_text = self.tok.decode(out[0], skip_special_tokens=True)
        weights = [x.weight.detach().to("cpu", copy=True) for x in self.mats]
        for x, o in zip(self.mats, self.originals):
            x.weight.copy_(o)
        out = self.m.generate(ids, max_new_tokens=60, do_sample=False, pad_token_id=self.tok.eos_token_id)
        for x, p in zip(self.mats, weights):
            x.weight.copy_(p)
        print(f"\n--- ORIGINAL ---\n{self.tok.decode(out[0], skip_special_tokens=True)}")
        print(f"\n--- PRUNED ({current:.1f} %) ---\n{pruned_text}")


def available_models():
    found = [str(p.relative_to(HERE)) for p in sorted(MODELS.glob("*")) if (p / "config.json").exists()]
    cache = Path.home() / ".cache" / "huggingface" / "hub"
    for p in sorted(cache.glob("models--*")):
        if any(p.glob("snapshots/*/config.json")) and any(p.glob("snapshots/*/*.safetensors")):
            name = p.name[len("models--"):].replace("--", "/")
            if any(s in name.lower() for s in ("smol", "qwen", "gemma", "phi", "llama", "mistral", "gpt")):
                found.append(name)
    return found


def ask_number(message, default):
    prompt = input(message).strip().replace(",", ".").replace("%", "")
    try:
        return float(prompt) if prompt else default
    except ValueError:
        print("That is not a number.")
        return default


def menu():
    pod, min_agreement, tolerance = None, 95.0, 0
    while True:
        print("\n" + "=" * 62)
        print(f" SensiLLM   model: {Path(pod.name).name if pod else 'none'}   "
              f"currently pruned: {pod.pct if pod else 0:.1f} %")
        print(f" criteria: {min_agreement:g} % agreement, {tolerance} lost questions allowed")
        print("=" * 62)
        print(" 1) Choose a model\n 2) Prune a percentage and measure\n 3) Find the maximum automatically\n"
              " 4) Save the pruned model\n 5) Compare: original vs pruned\n 6) Change the criteria\n 0) Exit")
        op = input("Option: ").strip()
        try:
            if op == "0":
                return
            elif op == "1":
                options = available_models()
                for i, n in enumerate(options, 1):
                    print(f"   {i}) {n}")
                r = input("Number, or type a folder or a Hugging Face model name: ").strip()
                if not r:
                    continue
                chosen = options[int(r) - 1] if r.isdigit() and 0 < int(r) <= len(options) else r
                path = HERE / chosen
                if (path / "config.json").exists():
                    chosen = str(path)
                elif chosen not in options and not Path(chosen).exists():
                    if input(f"'{chosen}' is not on this computer. Download it from Hugging Face? (y/n): ").lower() != "y":
                        continue
                pod = None
                gc.collect()
                torch.cuda.empty_cache() if DEVICE == "cuda" else None
                pod = SensiLLM(chosen, min_agreement, tolerance)
            elif op == "6":
                min_agreement = ask_number("Minimum agreement in % (Enter = 95): ", 95.0)
                tolerance = int(ask_number("Lost questions allowed (Enter = 0): ", 0))
                if pod:
                    pod.min_agreement, pod.tolerance = min_agreement, tolerance
            elif pod is None:
                print("Choose a model first (option 1).")
            elif op == "2":
                pod.evaluate(ask_number("Percentage to prune (Enter = 10): ", 10.0))
            elif op == "3":
                pod.find_maximum()
            elif op == "4":
                pod.save()
            elif op == "5":
                prompt = input("Type the beginning of a text: ").strip()
                if prompt:
                    pod.generate(prompt)
        except (Exception, SystemExit) as e:
            print(f"\nFailed: {type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--pct", type=float)
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--min-agreement", type=float, default=95.0)
    ap.add_argument("--tolerance", type=int, default=0)
    a = ap.parse_args()
    if not a.model:
        return menu()
    path = HERE / a.model
    pod = SensiLLM(str(path) if (path / "config.json").exists() else a.model, a.min_agreement, a.tolerance)
    if a.auto:
        pod.find_maximum()
    else:
        pod.evaluate(10.0 if a.pct is None else a.pct)
    if a.save:
        pod.save()


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
