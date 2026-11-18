"""sft_train.make_val_callback on CPU with a tiny random GPT-2 (no GPU, no real model, no download).

The real trainer's compute_loss needs liger (Triton, GPU) and the Gemma model, so the CPU stand-in below has the same
contract: per-sequence mean CE over label != -100, position t predicting t+1. What is proved:
- training with the val callback is bit-identical to training without it (losses and final weights), with dropout on
  so a val pass that drew from the RNG or left the model in train mode would change the run;
- VAL is computed every val_every optimizer steps and at the end, logged to stdout, trainer.log_history and on_result;
- val_loss equals a direct token-weighted CE over the val rows with the final weights; seq_mean the per-sequence mean;
- the model is back in train mode and no parameter has a gradient left by the val pass.
Run: uv run pytest training/tests -q
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")   # CPU only: the 5090 belongs to the main session

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
import sft_train  # noqa: E402

VOCAB = 50


def rows_of(n, seed, lo=6, hi=20):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        L = int(torch.randint(lo, hi, (1,), generator=g))
        ids = torch.randint(0, VOCAB, (L,), generator=g).tolist()
        a = int(torch.randint(1, L - 2, (1,), generator=g))
        labels = [-100] * a + ids[a:]                     # one loss span at the end, like a packed target
        out.append({"input_ids": ids, "labels": labels})
    return out


class ListData(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def collate(batch):
    assert len(batch) == 1
    return {k: torch.tensor([batch[0][k]]) for k in ("input_ids", "labels")}


def seq_loss(model, inputs):
    """The FusedCETrainer contract on CPU: mean CE over the sequence's loss tokens."""
    logits = model(input_ids=inputs["input_ids"]).logits[:, :-1]
    y = inputs["labels"][:, 1:]
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1),
                                             ignore_index=-100)


class CPUTrainer(transformers.Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        return seq_loss(model, inputs)


def tiny_model():
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=VOCAB, n_positions=32, n_embd=16, n_layer=2, n_head=2,
                                  resid_pdrop=0.2, embd_pdrop=0.2, attn_pdrop=0.2)
    return transformers.GPT2LMHeadModel(cfg)


def train(tmp_path, val_rows=None, every=3, steps=7):
    model = tiny_model()
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path), use_cpu=True, report_to="none", per_device_train_batch_size=1,
        gradient_accumulation_steps=2, max_steps=steps, learning_rate=1e-2, lr_scheduler_type="cosine",
        warmup_ratio=0.1, seed=0, logging_steps=1, save_strategy="no", dataloader_num_workers=0,
        remove_unused_columns=False)
    trainer = CPUTrainer(model=model, args=args, train_dataset=ListData(rows_of(24, seed=1)), data_collator=collate)
    trainer.model_accepts_loss_kwargs = False
    got = []
    if val_rows is not None:
        trainer.add_callback(sft_train.make_val_callback(val_rows, every, collate, got.append).bind(trainer))
    trainer.train()
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    return trainer, model, losses, got


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    val_rows = rows_of(5, seed=2)
    base = train(tmp_path_factory.mktemp("base"))
    with_val = train(tmp_path_factory.mktemp("val"), val_rows)
    return base, with_val, val_rows


def test_training_unchanged_by_val(runs):
    (_, m0, l0, _), (_, m1, l1, _), _ = runs
    assert len(l0) == 7 and l0 == l1
    for (n, p0), (_, p1) in zip(m0.named_parameters(), m1.named_parameters()):
        assert torch.equal(p0, p1), n


def test_val_schedule_and_logs(runs, capsys):
    _, (trainer, _, _, got), val_rows = runs
    assert [r["step"] for r in got] == [3, 6, 7]                 # every 3 steps + the last step, once
    logged = [h for h in trainer.state.log_history if "val_loss" in h]
    assert [h["step"] for h in logged] == [3, 6, 7]
    assert all(r["sequences"] == len(val_rows) for r in got)
    assert got[0]["tokens"] == sum(sum(l != -100 for l in r["labels"][1:]) for r in val_rows)


def test_val_loss_matches_direct_computation(runs):
    _, (_, model, _, got), val_rows = runs
    model.eval()
    tot = n = 0.0
    means = []
    with torch.no_grad():
        for r in val_rows:
            inp = collate([r])
            k = int((inp["labels"][:, 1:] != -100).sum())
            loss = float(seq_loss(model, inp))
            means.append(loss)
            tot += loss * k
            n += k
    assert got[-1]["val_loss"] == pytest.approx(tot / n, rel=1e-6)
    assert got[-1]["val_seq_mean"] == pytest.approx(sum(means) / len(means), rel=1e-6)


def test_model_back_in_train_mode_without_grads(tmp_path):
    model = tiny_model()
    args = transformers.TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to="none",
                                          per_device_train_batch_size=1, max_steps=1, save_strategy="no")
    trainer = CPUTrainer(model=model, args=args, train_dataset=ListData(rows_of(2, seed=3)), data_collator=collate)
    cb = sft_train.make_val_callback(rows_of(3, seed=4), 7, collate).bind(trainer)
    model.train()
    res = cb.evaluate(0)
    assert model.training and res["val_loss"] > 0
    assert all(p.grad is None for p in model.parameters())


def test_val_line_on_stdout(tmp_path, capsys):
    model = tiny_model()
    args = transformers.TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to="none",
                                          per_device_train_batch_size=1, max_steps=1, save_strategy="no")
    trainer = CPUTrainer(model=model, args=args, train_dataset=ListData(rows_of(2, seed=3)), data_collator=collate)
    sft_train.make_val_callback(rows_of(2, seed=4), 7, collate).bind(trainer).evaluate(14)
    out = capsys.readouterr().out
    assert out.startswith("VAL step=14 val_loss=") and " tokens=" in out and " sequences=2 " in out


def test_config_without_val_data_adds_no_callback():
    """main() adds ValLoss only under `if cfg.get("val_data")` (read the source: no other call site)."""
    src = (ROOT / "training/sft_train.py").read_text()
    main = src[src.index("def main("):]
    assert main.count("make_val_callback(") == 1 and 'if cfg.get("val_data"):' in main
    assert main.index('if cfg.get("val_data"):') < main.index("PackedDataset(ROOT / cfg[\"val_data\"]")


def test_init_adapter_loads_saved_lora(tmp_path):
    """init_adapter: a saved LoRA replaces the zero-B init; a LoRA of another rank stops the run."""
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict

    def lora(r):
        torch.manual_seed(0)
        return get_peft_model(tiny_model(), LoraConfig(r=r, lora_alpha=2 * r, target_modules=["c_attn"]))

    a = lora(4)
    with torch.no_grad():
        for n, p in a.named_parameters():
            if "lora_B" in n:
                p.add_(0.5)
    a.save_pretrained(tmp_path / "a")
    b = lora(4)
    assert all(float(p.abs().sum()) == 0 for n, p in b.named_parameters() if "lora_B" in n)
    n = sft_train.load_init_adapter(b, tmp_path / "a")
    sa, sb = get_peft_model_state_dict(a), get_peft_model_state_dict(b)
    assert n == len(sa) > 0 and all(torch.equal(sa[k], sb[k]) for k in sa)
    with pytest.raises(AssertionError):
        sft_train.load_init_adapter(lora(8), tmp_path / "a")
