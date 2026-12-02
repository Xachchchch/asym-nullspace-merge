"""Controlled, paired downstream evaluation of same-base LoRA merges."""

import argparse
import csv
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random

from datasets import load_dataset
from huggingface_hub import HfApi, snapshot_download
import numpy as np
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from audit_lora_geometry import project, update_norm, update_svd


MODEL = "Qwen/Qwen2.5-0.5B"
TASKS = {
    "sst2": ("stanfordnlp/sst2", "sentence", "validation", ("negative", "positive")),
    "ag_news": ("fancyzhx/ag_news", "text", "test", ("World", "Sports", "Business", "Sci/Tech")),
}
MODES = ("add", "left", "right", "two_sided", "energy_matched_add")
RANK = 8
TRAIN_EPOCHS = 2
LEARNING_RATE = 0.001
MAX_TOKENS = 128


class LoRALinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(RANK, base.in_features, device=base.weight.device))
        self.b = nn.Parameter(torch.zeros(base.out_features, RANK, device=base.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, inputs):
        update = F.linear(F.linear(inputs, self.a.to(inputs.dtype)), self.b.to(inputs.dtype))
        return self.base(inputs) + update


def prepare(output, model_name):
    # Once written, the manifest pins replicas and resumed runs to the same data.
    manifest_path = output / "revisions.json"
    if manifest_path.exists():
        revisions = json.loads(manifest_path.read_text())
    else:
        api = HfApi()
        revisions = {
            "base": api.model_info(model_name).sha,
            **{task: api.dataset_info(spec[0]).sha for task, spec in TASKS.items()},
        }
        manifest_path.write_text(json.dumps(revisions, indent=2) + "\n")
    # A direct local folder avoids the Windows cache's symlink privileges.
    local_model = output.parent / f"base-{revisions['base']}" if os.name == "nt" else None
    snapshot = snapshot_download(model_name, revision=revisions["base"], local_dir=local_model,
                                 allow_patterns=["*.json", "model.safetensors", "merges.txt", "vocab.json"])
    datasets = {}
    for task, (repository, _, held_out, _) in TASKS.items():
        revision = revisions[task]
        if os.name == "nt":
            files = Path(snapshot_download(repository, repo_type="dataset", revision=revision,
                                           local_dir=output.parent / f"{task}-{revision}",
                                           allow_patterns=[f"data/{part}-*.parquet" for part in ("train", held_out)]))
            splits = {part: sorted(str(path) for path in (files / "data").glob(f"{part}-*.parquet"))
                      for part in ("train", held_out)}
            datasets[task] = load_dataset("parquet", data_files=splits)
        else:
            dataset = load_dataset(repository, revision=revision)
            cache_files = [item["filename"] for split in dataset.values() for item in split.cache_files]
            if not cache_files or any(revision not in Path(file).parts for file in cache_files):
                raise ValueError(f"Could not verify the cached dataset revision for {task}")
            datasets[task] = dataset
    return snapshot, datasets, revisions


def balanced_subset(rows, labels, limit, seed):
    if limit is None:
        return rows
    if limit % labels:
        raise ValueError("Subset size must be a multiple of the number of classes")
    rng = random.Random(seed)
    per_label = limit // labels
    selected = [i for label in range(labels)
                for i in rng.sample([i for i, _, y in rows if y == label], per_label)]
    by_id = {row[0]: row for row in rows}
    return [by_id[i] for i in sorted(selected)]


def data_for_task(task, dataset, train_count, evaluation_count, seed, tokenizer):
    _, text_field, test_split, labels = TASKS[task]
    held_out = [(i, row[text_field], row["label"]) for i, row in enumerate(dataset[test_split])]
    test_text = {" ".join(text.casefold().split()) for _, text, _ in held_out}
    train_rows = [(i, row[text_field], row["label"]) for i, row in enumerate(dataset["train"])
                  if " ".join(row[text_field].casefold().split()) not in test_text]
    train = balanced_subset(train_rows, len(labels), train_count, seed)
    evaluation = balanced_subset(held_out, len(labels), evaluation_count, 9173)
    choices = ", ".join(f"{chr(65 + i)}. {label}" for i, label in enumerate(labels))
    prefix = tokenizer.encode(f"Classify the text. Options: {choices}.\nText: ", add_special_tokens=False)
    suffix = tokenizer.encode("\nAnswer:", add_special_tokens=False)
    label_ids = [tokenizer.encode(f" {chr(65 + i)}", add_special_tokens=False) for i in range(len(labels))]
    if any(len(ids) != 1 for ids in label_ids) or len({ids[0] for ids in label_ids}) != len(labels):
        raise ValueError(f"Expected distinct single-token label choices for {task}: {label_ids}")
    room = MAX_TOKENS - len(prefix) - len(suffix)

    def encode(rows):
        tokens = tokenizer([row[1] for row in rows], truncation=True, max_length=room,
                           add_special_tokens=False)["input_ids"]
        return [(row[0], prefix + middle + suffix, row[2]) for row, middle in zip(rows, tokens, strict=True)]

    return encode(train), encode(evaluation), [ids[0] for ids in label_ids]


def batches(rows, batch_size, pad_id, device):
    for start in range(0, len(rows), batch_size):
        rows_batch = rows[start:start + batch_size]
        ids, tokens, labels = zip(*rows_batch, strict=True)
        lengths = torch.tensor([len(t) for t in tokens], device=device)
        width = max(map(len, tokens))
        input_ids = torch.tensor([t + [pad_id] * (width - len(t)) for t in tokens], device=device)
        attention = torch.arange(width, device=device)[None, :] < lengths[:, None]
        yield ids, input_ids, attention, lengths, torch.tensor(labels, device=device)


def scores(model, input_ids, attention, lengths, candidate_weights):
    hidden = model.model(input_ids=input_ids, attention_mask=attention, use_cache=False).last_hidden_state
    last_token = hidden[torch.arange(len(lengths), device=lengths.device), lengths - 1]
    return F.linear(last_token, candidate_weights).float()


def fit_adapter(model, parents, train, batch_size, pad_id, device, candidate_weights, seed):
    torch.manual_seed(seed)
    model.train()
    modules = {}
    for name, (parent, leaf) in parents.items():
        modules[name] = LoRALinear(getattr(parent, leaf))
        setattr(parent, leaf, modules[name])
    parameters = [parameter for module in modules.values() for parameter in (module.a, module.b)]
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=0)
    for epoch in range(TRAIN_EPOCHS):
        shuffled = list(train)
        random.Random(seed + epoch).shuffle(shuffled)
        epoch_loss = []
        for _, ids, attention, lengths, label in batches(shuffled, batch_size, pad_id, device):
            optimizer.zero_grad(set_to_none=True)
            logits = scores(model, ids, attention, lengths, candidate_weights)
            loss = F.cross_entropy(logits, label)
            loss.backward()
            optimizer.step()
            epoch_loss.append(loss.detach().item())
        print(f"epoch {epoch + 1}, mean batch loss {np.mean(epoch_loss):.4f}", flush=True)
    factors = {name: (module.b.detach().cpu().numpy().astype(np.float64),
                      module.a.detach().cpu().numpy().astype(np.float64)) for name, module in modules.items()}
    for name, (parent, leaf) in parents.items():
        setattr(parent, leaf, modules[name].base)
    return factors


def merge_variants(primary, secondary):
    updates = {mode: {} for mode in MODES}
    energy = {mode: 0.0 for mode in MODES}
    for name, (b, a) in secondary.items():
        u, s, v = update_svd(*primary[name])
        active = s > s[0] * max(b.shape[0], a.shape[1]) * np.finfo(s.dtype).eps
        u, v = u[:, active], v[:, active]
        b_projected, a_projected = project(b, a, u, v)
        alternatives = {"add": (b, a), "left": (b_projected, a),
                        "right": (b, a_projected), "two_sided": (b_projected, a_projected)}
        for mode, factors in alternatives.items():
            updates[mode][name] = factors
            energy[mode] += update_norm(*factors) ** 2
    multiplier = math.sqrt(energy["two_sided"] / energy["add"])
    updates["energy_matched_add"] = {name: (multiplier * b, a) for name, (b, a) in secondary.items()}
    energy["energy_matched_add"] = energy["two_sided"]
    return updates, {mode: value / energy["add"] for mode, value in energy.items()}


@torch.no_grad()
def use_updates(model, originals, *adapters):
    for name, base in originals.items():
        weight = model.get_submodule(name).weight
        merged = base.float()
        for adapter in adapters:
            b, a = adapter[name]
            delta = torch.as_tensor(b @ a, dtype=torch.float32, device=weight.device)
            merged = merged + delta
        weight.copy_(merged)


@torch.inference_mode()
def predict(model, rows, batch_size, pad_id, device, candidate_weights):
    predictions = []
    for batch_ids, ids, attention, lengths, labels in batches(rows, batch_size, pad_id, device):
        logits = scores(model, ids, attention, lengths, candidate_weights)
        predictions.extend(zip(batch_ids, labels.tolist(), logits.argmax(1).tolist(), strict=True))
    return predictions


def paired_change(reference, candidate):
    if [(i, y) for i, y, _ in reference] != [(i, y) for i, y, _ in candidate]:
        raise ValueError("Evaluation IDs or labels changed between methods")
    base_ok = np.array([p == y for _, y, p in reference])
    candidate_ok = np.array([p == y for _, y, p in candidate])
    difference = candidate_ok.astype(np.int8) - base_ok.astype(np.int8)
    # Paired percentile bootstrap, stratified by the true class.
    rng = np.random.default_rng(5621)
    labels = np.array([y for _, y, _ in reference])
    bootstrap = np.zeros(10_000)
    for label in np.unique(labels):
        subset = difference[labels == label]
        probabilities = [(subset == change).mean() for change in (-1, 0, 1)]
        counts = rng.multinomial(len(subset), probabilities, size=len(bootstrap))
        bootstrap += counts[:, 2] - counts[:, 0]
    return {"delta_pp": 100 * difference.mean(),
            "ci95_pp": (100 * np.quantile(bootstrap / len(reference), [.025, .975])).tolist(),
            "gained": int((difference == 1).sum()), "lost": int((difference == -1).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=MODEL, help="A base model with q_proj and v_proj targets")
    parser.add_argument("--prepare", action="store_true", help="Cache model and dataset snapshots only")
    parser.add_argument("--cuda", action="store_true", help="Require CUDA and use BF16 for the base model")
    parser.add_argument("--train-count", type=int, default=512)
    parser.add_argument("--sst2-count", type=int, help="Balanced subset size instead of full validation split")
    parser.add_argument("--news-count", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=17291)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    snapshot, datasets, revisions = prepare(output, args.model)
    if args.prepare:
        print(f"Prepared {revisions}", flush=True)
        return
    device = torch.device("cuda" if args.cuda else "cpu")
    if args.cuda and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("This run requires a CUDA GPU with BF16 support")
    dtype = torch.bfloat16 if args.cuda else torch.float32
    torch.set_num_threads(min(4, torch.get_num_threads()))
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    model = AutoModelForCausalLM.from_pretrained(snapshot, torch_dtype=dtype).to(device)
    model.requires_grad_(False)
    parents = {name: (model.get_submodule(name.rsplit(".", 1)[0]), name.rsplit(".", 1)[1])
               for name, module in model.named_modules()
               if isinstance(module, nn.Linear) and name.rpartition(".")[-1] in {"q_proj", "v_proj"}}
    if len(parents) != 2 * model.config.num_hidden_layers:
        raise ValueError(f"Unexpected number of shared target modules: {len(parents)}")
    originals = {name: model.get_submodule(name).weight.detach().clone() for name in parents}
    evaluation_counts = {"sst2": args.sst2_count, "ag_news": args.news_count}
    data = {task: data_for_task(task, dataset, args.train_count, evaluation_counts[task], args.seed, tokenizer)
            for task, dataset in datasets.items()}
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    weights = {task: model.lm_head.weight.detach()[label_ids] for task, (_, _, label_ids) in data.items()}
    adapters = {}
    for i, (task, (train, _, _)) in enumerate(data.items()):
        print(f"Training {task} ({len(train)} examples)", flush=True)
        adapters[task] = fit_adapter(model, parents, train, args.batch_size, pad, device, weights[task], args.seed + i)
        save_file({f"{name}.{kind}": torch.from_numpy(factor).float()
                   for name, pair in adapters[task].items()
                   for kind, factor in zip(("b", "a"), pair, strict=True)}, output / f"{task}.safetensors")

    metadata = {"base": args.model, "revisions": revisions, "seed": args.seed, "batch_size": args.batch_size,
                "rank": RANK, "epochs": TRAIN_EPOCHS, "learning_rate": LEARNING_RATE, "max_tokens": MAX_TOKENS,
                "shared_modules": len(parents), "base_dtype": str(dtype),
                "device": torch.cuda.get_device_name() if args.cuda else "cpu",
                "versions": {name: importlib.metadata.version(name) for name in
                             ("torch", "transformers", "datasets", "huggingface-hub", "numpy", "safetensors")},
                "tasks": {task: {"train_ids": [i for i, _, _ in train], "eval_size": len(test),
                                 "eval_split": TASKS[task][2], "label_token_ids": label_ids}
                          for task, (train, test, label_ids) in data.items()}}

    model.eval()
    predictions = {}
    metrics = {}
    energy = {}
    with (output / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("variant", "task", "row_id", "gold", "prediction"))

        def evaluate(name, *chosen_adapters):
            use_updates(model, originals, *chosen_adapters)
            predictions[name] = {}
            metrics[name] = {}
            for task, (_, rows, _) in data.items():
                pred = predict(model, rows, args.batch_size * 2, pad, device, weights[task])
                predictions[name][task] = pred
                writer.writerows((name, task, *row) for row in pred)
                accuracy = sum(y == p for _, y, p in pred) / len(pred)
                metrics[name][task] = {"accuracy": accuracy, "count": len(pred)}
                if chosen_adapters and name not in adapters:
                    primary = name.split("/", 1)[0]
                    reference = primary if task == primary else next(t for t in adapters if t != primary)
                    metrics[name][task]["vs_isolated"] = paired_change(predictions[reference][task], pred)
            file.flush()
            print(f"Evaluated {name}: " + ", ".join(f"{t}={v['accuracy']:.3f}" for t, v in metrics[name].items()),
                  flush=True)

        evaluate("base")
        for task, adapter in adapters.items():
            evaluate(task, adapter)
        for primary, master in adapters.items():
            secondary = next(t for t in adapters if t != primary)
            variants, energy[primary] = merge_variants(master, adapters[secondary])
            for mode, plugin in variants.items():
                evaluate(f"{primary}/{mode}", master, plugin)

    result = {"protocol": metadata, "variants": metrics, "retained_secondary_energy": energy}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
