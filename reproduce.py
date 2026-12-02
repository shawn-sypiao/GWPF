#!/usr/bin/env python3
"""Download, evaluate or train the main GWPF model on the three wind farms."""

import argparse
import json
from pathlib import Path
import sys

from tools.fetch_aligned import MANIFEST, prepare


ROOT = Path(__file__).resolve().parent
FARMS = {1: "Kelmarsh", 2: "Penmanshiel", 3: "Hill of Towie"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true", help="Train from seed 2026 and evaluate the best weight")
    mode.add_argument("--smoke", action="store_true", help="Train, validate and test on one batch each")
    mode.add_argument("--download-only", action="store_true", help="Fetch and verify the release data")
    parser.add_argument("--dataset", type=int, choices=FARMS, nargs="+", default=list(FARMS))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or a CUDA device such as cuda:1")
    parser.add_argument("--archive", type=Path, help="Use a local copy of the versioned data ZIP")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/gwpf-aligned-v1")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if not (args.device in {"auto", "cpu", "cuda"} or
            (args.device.startswith("cuda:") and args.device[5:].isdigit())):
        parser.error("Use auto, cpu, cuda or cuda:<index> for --device")
    return args


def run(args, data_dir):
    import fcntl
    import math

    import numpy as np
    import torch

    from models.gwpf import GWPF

    batch_size = 128
    seed = 2026
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and (
        not torch.cuda.is_available() or (device.index is not None and device.index >= torch.cuda.device_count())
    ):
        raise ValueError(f"CUDA device unavailable: {device_name}")
    torch.set_num_threads(2)
    references = json.loads((data_dir / MANIFEST).read_text())["references"]

    @torch.no_grad()
    def evaluate(model, data, indices):
        model.eval()
        sums = torch.zeros(2, 3, dtype=torch.float64, device=device)
        for batch in indices.split(batch_size):
            scada, weather, target, mask = (tensor[batch] for tensor in data)
            pred = model(scada, weather)
            for row, horizon in enumerate((3, 6)):
                error = (pred[:, :horizon] - target[:, :horizon]).double()
                valid = mask[:, :horizon]
                sums[row] += torch.stack(
                    ((error.abs() * valid).sum(), (error.square() * valid).sum(), valid.sum())
                )
        result = {}
        for horizon, (absolute, squared, count) in zip(("3h", "6h"), sums.tolist()):
            if count == 0:
                raise ValueError(f"No valid targets at {horizon}")
            result[horizon] = dict(mae=absolute / count, rmse=math.sqrt(squared / count), valid_count=int(count))
        return result

    def train(model, data, indices, path, smoke):
        epochs = 1 if smoke else 100
        patience = 20
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        scada, weather, targets, masks = data
        best, best_epoch = math.inf, 0
        train_ids = indices["train"]
        for epoch in range(1, epochs + 1):
            model.train()
            order = train_ids[torch.randperm(len(train_ids), device=device)]
            for batch in order.split(batch_size):
                prediction = model(scada[batch], weather[batch])
                valid = masks[batch]
                loss = ((prediction - targets[batch]).square() * valid).sum() / valid.sum().clamp_min(1)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            score = evaluate(model, data, indices["val"])["6h"]["rmse"]
            if not math.isfinite(score):
                raise ValueError(f"Non-finite validation RMSE at epoch {epoch}")
            print(f"Epoch {epoch:03d}  validation 6h RMSE {score:.6f}", flush=True)
            if score < best:
                best, best_epoch = score, epoch
                temporary = path.with_suffix(".pt.tmp")
                torch.save(model.state_dict(), temporary)
                temporary.replace(path)
            if epoch - best_epoch >= patience:
                break
        return dict(best_epoch=best_epoch, epochs=epoch, validation_rmse6=best)

    mode = "smoke" if args.smoke else "train" if args.train else "test"
    for number in dict.fromkeys(args.dataset):
        dataset = f"dataset{number}"
        folder = data_dir / "data/aligned" / dataset
        meta = json.loads((folder / "meta.json").read_text())
        if meta["input_contract"] != "aligned_v1":
            raise ValueError(f"Expected aligned_v1 model inputs in {folder}")
        print(f"\n{FARMS[number]}  [{device}]", flush=True)

        def load(name):
            return torch.from_numpy(np.load(folder / f"{name}.npy", allow_pickle=False)).to(device)

        data = tuple(load(name) for name in ("S", "G", "Y", "mask"))
        indices = {name: load(name) for name in ("train", "val", "test")}
        if args.smoke:
            indices = {name: selected[:batch_size] for name, selected in indices.items()}
        turbines, cells = len(meta["turbine_ids"]), len(meta["grid"]["flat_ids"])
        torch.manual_seed(seed)
        model = GWPF(turbines, cells).to(device)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        if parameters != references[dataset]["parameters"]:
            raise ValueError(f"Model size differs from the reference for {FARMS[number]}")

        output = args.output / mode / dataset
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = data_dir / "checkpoints" / dataset / "best.pt"
            training = {}
            if args.train or args.smoke:
                path = output / "best.pt"
                training = train(model, data, indices, path, args.smoke)
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
            metrics = evaluate(model, data, indices["test"])
            if mode == "test":
                expected = references[dataset]["test"]
                for horizon, scores in metrics.items():
                    if scores["valid_count"] != expected[horizon]["valid_count"] or any(
                        abs(scores[key] - expected[horizon][key]) > 2e-5 or not math.isfinite(scores[key])
                        for key in ("mae", "rmse")
                    ):
                        raise ValueError(f"{FARMS[number]} {horizon} differs from the released reference: {scores}")
            result = dict(
                farm=FARMS[number], mode=mode, device=str(device), seed=seed, input_contract="aligned_v1",
                parameters=parameters, test=metrics, **training,
            )
            temporary = output / "result.json.tmp"
            temporary.write_text(json.dumps(result, indent=2) + "\n")
            temporary.replace(output / "result.json")
        print(f"{parameters:,} parameters", flush=True)
        for horizon, scores in metrics.items():
            print(f"{horizon} MAE {scores['mae']:.6f}  RMSE {scores['rmse']:.6f}", flush=True)


def main():
    args = parse_args()
    try:
        data_dir = prepare(args.data_dir.resolve(), args.archive)
        if not args.download_only:
            run(args, data_dir)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"GWPF: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
