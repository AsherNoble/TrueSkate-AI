"""Reconcile a single bounded Pico training run across launcher and worker restarts."""
import hashlib
import json
from types import SimpleNamespace
import uuid

from train_trick_modal import (MODELS_VOLUME, PICO_RUNS, OVERHEAD_USD, execute,
                              hourly_usd, save_atomic)


class ModalCampaign:
    def __init__(self, root, run, bundle):
        import modal
        self.modal = modal
        self.run, self.root, self.bundle = run, root, bundle
        self.registry = modal.Dict.from_name("trueskate-pico-launches", create_if_missing=True)
        self.volume = modal.Volume.from_name(MODELS_VOLUME)

    def launch(self, token, seconds, resume):
        args = SimpleNamespace(command="train", run=self.run, bundle_hash=self.bundle, epochs=60,
                               base_channels=None, batch_size=1, resume=resume, pico=True, test_after=True,
                               approved_budget_usd=20, max_seconds=seconds, launch_token=token,
                               job_file=self.root / (token + ".json"))
        return execute(args)["job_id"]

    def lookup(self, token):
        local = self.root / (token + ".json")
        if local.exists():
            try:
                return json.loads(local.read_text())["job_id"]
            except (KeyError, json.JSONDecodeError):
                pass
        return self.registry.get(token)

    def status(self, job):
        graph = self.modal.FunctionCall.from_id(job).get_call_graph()
        matches = [row.status.name for row in graph if row.function_call_id == job]
        return matches[0] if len(matches) == 1 else "PENDING"

    def checkpoint(self):
        def chunks(name):
            return self.volume.read_file(f"{PICO_RUNS}/{self.run}/{name}")

        def read(name):
            return json.loads(b"".join(chunks(name)))

        def digest(name):
            value = hashlib.sha256()
            for chunk in chunks(name):
                value.update(chunk)
            return value.hexdigest()

        latest = read("latest.json")
        epoch = int(latest["epoch"])
        if latest["checkpoint"] != f"epoch-{epoch:03}.pt" or digest(latest["checkpoint"]) != latest["sha256"]:
            raise ValueError("unverified training checkpoint")
        if read("config.json")["identity"]["bundle"] != self.bundle:
            raise ValueError("wrong bundle in training output")
        if not read(f"validation-{epoch:03}.json")["summary"]:
            raise ValueError("missing validation result")
        if latest["complete"]:
            exposure = read("test-exposure.json")
            chosen = latest["best_checkpoint"]
            if (exposure["bundle"] != self.bundle or exposure["checkpoint"] != chosen or
                    digest(chosen) != exposure["checkpoint_sha256"] or not read("test-results.json")["summary"]):
                raise ValueError("test output or selected checkpoint unverified")
        return latest


def handoff(root, client, run, bundle):
    path = root / "training-ledger.json"
    if not path.exists() and any((root / name).exists() for name in ("modal-launch-intent.json", "modal-job.json")):
        raise RuntimeError("reconcile historical Modal launch before starting a new training ledger")
    state = json.loads(path.read_text()) if path.exists() else dict(run=run, bundle=bundle, attempts=[])
    if (state["run"], state["bundle"]) != (run, bundle):
        raise ValueError("training ledger belongs to another run")
    if state.get("complete"):
        return True
    attempts = state["attempts"]
    if attempts:
        last = attempts[-1]
        job = last.get("job") or client.lookup(last["token"])
        if not job:
            return False
        last["job"] = job
        save_atomic(path, state)
        status = client.status(job)
        if status not in {"SUCCESS", "TERMINATED", "TIMEOUT", "FAILURE", "INIT_FAILURE"}:
            return False
        progress = client.checkpoint()
        if progress["complete"]:
            state["complete"] = progress
            save_atomic(path, state)
            return True
        if status not in {"TERMINATED", "TIMEOUT"}:
            raise RuntimeError(f"worker ended with {status} and incomplete outputs")
    # Charge the entire reserved runtime, even when the launcher missed the interruption.
    available = 20 - sum(a["reserved_usd"] for a in attempts) - OVERHEAD_USD
    seconds = min(43200, int(available * 3600 / hourly_usd()))
    if seconds < 60:
        raise RuntimeError("cumulative training budget exhausted")
    attempt = dict(token=str(uuid.uuid4()), seconds=seconds,
                   reserved_usd=seconds * hourly_usd() / 3600 + OVERHEAD_USD)
    attempts.append(attempt)
    save_atomic(path, state)
    attempt["job"] = client.launch(attempt["token"], seconds, resume=len(attempts) > 1)
    save_atomic(path, state)
    return False
