"""Tapis calls: training jobs, dataset copies, and their results.

Training does not run in this container. The service searches for an
architecture, submits a Tapis job that trains it on SDSC Expanse, polls until
the job finishes, then downloads the resulting model. Uploaded datasets reach
Expanse the same way, as jobs. This module owns every Tapis interaction;
nas_runner and dataset_service drive it.

Every call is made with the user's own login: the access token passed in,
which the ICICLE pod gives this service, or a renewal of a login the user let
the service keep while their training runs (see user_tokens). The service's
own OAuth client is used only for that keeping and renewing.

When Tapis doesn't answer or fails itself, as in an outage, the calls a
running job depends on -- its state, how it ended, its files -- wait and try
again (_until_answered) rather than fail the job.

The jobs run through two apps in tapis/, owned by one ICICLE account and
shared with all ICICLE users. Each app fixes where and how its jobs run --
system, folders, allocation, queue, image -- so a request only names the app
and gives the job's own arguments, and Tapis lends the app owner's folder
permissions to whoever runs it.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from typing import Callable, Optional, TypeVar

from ..config import settings
from . import user_tokens

# Tapis job states that mean "no longer progressing".
TERMINAL_STATES = {"FINISHED", "FAILED", "CANCELLED"}
# States before Tapis has copied a job's input files into the job's folder.
INPUT_STATES = {"PENDING", "PROCESSING_INPUTS", "STAGING_INPUTS"}

# Files a finished training job leaves in its output folder.
MODEL_FILE = "model.pt"                      # TorchScript, when the job exports it
CHECKPOINT_FILE = "best-params_rank0.pth"    # always present
METRICS_FILE = "best_metrics.json"
LOG_FILE = "tapisjob.out"
EPOCHS_FILE = "train_metrics.csv"            # a line per epoch trained in that job

# The Tapis system the apps run their jobs on (execSystemId in tapis/*.app.json).
# ICICLE gives access to it only to the accounts on its list, on request.
EXPANSE_SYSTEM = "expanse-tapis-static"
EXPANSE_ACCESS_CONTACT = "Brijesh Brunda Yogananda (brundayogananda.1@osu.edu)"

# Where the upload app keeps each upload: a folder per upload job, named after
# the job, holding the dataset's archive (tapis/fnas-lcd-expanse-upload-*.json).
# On expanse-tapis-static, Tapis paths start at harvest's scratch space.
EXPANSE_ROOT = "/expanse/lustre/scratch/harvest/temp_project"
UPLOADS_DIR = f"{EXPANSE_ROOT}/jobs/fnas-lcd/uploads"
_JOB_UUID = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}-[0-9]{3}"
_DATASET_PATH = re.compile(rf"^{re.escape(UPLOADS_DIR)}/({_JOB_UUID})/dataset$")


class TapisNotConfigured(RuntimeError):
    """Raised when remote training is requested but cannot be done."""


def dataset_path(upload_job_uuid: str) -> str:
    """The path the site records for the dataset of the upload job with this
    id (datasets.remote_path): that job's dataset/ folder, where uploads used
    to be unpacked. Uploads now keep dataset.tar, which each training job
    unpacks (src/training/expanse_job.py)."""
    return f"{UPLOADS_DIR}/{upload_job_uuid}/dataset"


def dataset_job_uuid(remote_path: Optional[str]) -> Optional[str]:
    """The id of the upload job that holds a dataset on Expanse, or None if
    `remote_path` isn't such a dataset (e.g. a path on another system)."""
    match = _DATASET_PATH.match(remote_path or "")
    return match.group(1) if match else None


def get_userinfo(access_token: str) -> str:
    """Return the Tapis username an access token belongs to."""
    import requests

    resp = requests.get(
        f"{settings.tapis_base_url}/v3/oauth2/userinfo",
        headers={"X-Tapis-Token": access_token},
        timeout=30,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Tapis userinfo request failed "
                           f"({resp.status_code}): {resp.text[:300]}")
    return resp.json()["result"]["username"]


def access_problem(username: Optional[str]) -> Optional[str]:
    """Why `username` can't start work on Expanse now, or None if Tapis
    confirms that their account may use EXPANSE_SYSTEM. Tapis refuses it to
    accounts not on ICICLE's list, and then their jobs' files too, so no
    training of theirs could finish. Tapis is asked up to 3 times, 5 s apart.
    If it neither confirms nor refuses, as in an outage, or the site has no
    login of theirs to ask with, as just before it expires, the user is told
    to try again later, so that only users Tapis lets in start anything."""
    import requests

    if not settings.tapis_enabled:
        return None
    token = user_tokens.current(username)
    for attempt in range(3 if token else 0):
        if attempt:
            time.sleep(5)
        try:
            status = requests.get(f"{settings.tapis_base_url}/v3/systems/{EXPANSE_SYSTEM}",
                                  headers={"X-Tapis-Token": token}, timeout=10).status_code
        except requests.RequestException:
            continue
        if status == 200:
            return None
        if status == 403:
            return (f"Your ICICLE account ({username}) doesn't have access to SDSC Expanse "
                    f"({EXPANSE_SYSTEM}), which FNAS-LCD needs to train your models. Ask "
                    f"{EXPANSE_ACCESS_CONTACT} to add your account, then try again.")
    return (f"FNAS-LCD couldn't check with Tapis that your ICICLE account ({username}) has "
            f"access to SDSC Expanse ({EXPANSE_SYSTEM}), which it needs to train your models. "
            "Please try again in a few minutes.")


# ── keeping a user's login (the service's OAuth client) ────────────────────

def _client_token_request(payload: dict) -> dict:
    """Ask Tapis for tokens as the service's OAuth client. Returns the new
    access token, and the refresh token with how many seconds it lasts
    (None if Tapis sent none)."""
    import requests

    resp = requests.post(f"{settings.tapis_base_url}/v3/oauth2/tokens", timeout=30, json={
        **payload, "client_id": settings.tapis_client_id, "client_key": settings.tapis_client_key})
    if resp.status_code >= 400:
        # Tapis's error messages can quote the request: hide the secrets in it.
        text = resp.text
        for secret in (settings.tapis_client_key, payload.get("refresh_token"), payload.get("code")):
            if secret:
                text = text.replace(secret, "<hidden>")
        raise requests.HTTPError(f"Tapis token request failed ({resp.status_code}): {text[:300]}",
                                 response=resp)
    result = resp.json()["result"]
    refresh = result.get("refresh_token") or {}
    return {"access_token": result["access_token"]["access_token"],
            "refresh_token": refresh.get("refresh_token"),
            "refresh_expires_in": refresh.get("expires_in")}


def exchange_login_code(code: str, redirect_uri: str) -> dict:
    """The tokens for the one-time code Tapis's login page sends back
    (see _client_token_request)."""
    return _client_token_request({"grant_type": "authorization_code", "code": code,
                                  "redirect_uri": redirect_uri})


def renew_login(refresh_token: str) -> dict:
    """New tokens for a kept login (see _client_token_request). Tapis
    replaces the refresh token too, and the old one stops working."""
    return _client_token_request({"grant_type": "refresh_token", "refresh_token": refresh_token})


# One tapipy client per token (keyed by its hash). Building one is slow-ish and, without a tenant
# id, asks the Tenants API for every tenant first; tokens change only every
# few hours per user, so a small cache saves both.
_clients: dict[str, object] = {}
_clients_lock = threading.Lock()


def _call(fn_name: str, token: str, **kwargs):
    """Invoke one Jobs API method with the given user's access token."""
    from tapipy.tapis import Tapis

    if not token:
        raise TapisNotConfigured("no Tapis login to act with")
    key = hashlib.sha256(token.encode()).hexdigest()
    with _clients_lock:
        client = _clients.get(key)
    if client is None:
        client = Tapis(base_url=settings.tapis_base_url,
                       tenant_id=user_tokens.token_claims(token).get("tapis/tenant_id"),
                       access_token=token)
        with _clients_lock:
            if len(_clients) >= 64:
                _clients.clear()
            _clients[key] = client
    return getattr(client.jobs, fn_name)(**kwargs)


def is_temporary(e: BaseException) -> bool:
    """Whether a failed Tapis call may work if tried again later: Tapis didn't
    answer, or answered that it failed itself (5xx) or is busy (429), as in an
    outage. Any other answer is Tapis refusing the request."""
    import requests
    from tapipy.errors import BaseTapyException

    response = getattr(e, "response", None)
    if response is not None:
        return response.status_code >= 500 or response.status_code == 429
    # No answer: requests' own errors, or tapipy's wrapping of them.
    return isinstance(e, requests.RequestException) or (
        isinstance(e, BaseTapyException) and e.request is not None)


T = TypeVar("T")


def _until_answered(username: str, call: Callable[[str], T], what: str,
                    stop: Optional[threading.Event] = None) -> Optional[T]:
    """call(token) with the user's newest token, tried again every poll
    interval while it fails temporarily (is_temporary), so that a Tapis
    outage delays a training instead of failing it. Returns call's result, or
    None if `stop` is set first. Raises if Tapis refuses the request."""
    stop = stop or threading.Event()
    noted = False
    while True:
        token = user_tokens.wait_for(username, stop)
        if token is None:
            return None
        try:
            return call(token)
        except Exception as e:  # noqa: BLE001
            if not is_temporary(e):
                raise
            if not noted:
                print(f"Tapis can't {what} for now ({e}); trying again every "
                      f"{settings.tapis_poll_seconds} s", flush=True)
                noted = True
        if stop.wait(settings.tapis_poll_seconds):
            return None


# ── submit ─────────────────────────────────────────────────────────────────

def build_job_body(
    *,
    name: str,
    structure_str: str,
    num_classes: int,
    remote_dataset_path: str,
    epochs: int,
    max_iters: Optional[int] = None,
    batch_size: Optional[int] = None,
    workers: Optional[int] = None,
    lr: Optional[float] = None,
    warmup: Optional[int] = None,
    max_minutes: Optional[int] = None,
    submitted_by: Optional[str] = None,
    resume_from: Optional[str] = None,
) -> dict:
    """Assemble a training job request.

    Several details here are load-bearing and were established by testing
    against the live system:

    * The architecture must be **single-quoted** inside the arg string. Tapis
      does not quote appArgs (applications define their own conventions), and
      the structure string contains parentheses, which are a bash syntax error
      unquoted in the generated tapisjob.sh.
    * max_iters truncates each *epoch*, it does not bound the run, so demo
      mode must also force epochs=1 — mirroring auto_nas._train_via_timm_trainer.
    * warmup must then be clamped below the epoch count. The cosine schedule
      asserts stop_instances > warmup_instances, so warming up for longer than
      the whole run aborts training partway through the first epoch.

    The job's folders, allocation, queue and container settings are fixed in
    the app, and the job script in the image (src/training/expanse_job.py)
    accepts only these arguments.

    `resume_from` names the training job whose training this one continues,
    from the checkpoints it saved before Expanse's time limit stopped it.
    """
    if resume_from is not None and not re.fullmatch(_JOB_UUID, resume_from):
        raise ValueError(f"not a training job id: {resume_from!r}")
    upload_uuid = dataset_job_uuid(remote_dataset_path)
    if upload_uuid is None:
        raise TapisNotConfigured(
            f"the dataset isn't on Expanse ({remote_dataset_path}), so it can't be trained there")
    if max_iters is not None:
        epochs = 1
    if warmup is not None:
        warmup = min(warmup, max(epochs - 1, 0))

    app_args = [
        {"name": "dataset", "arg": f"--dataset {upload_uuid}"},
        {"name": "plainnet_struct", "arg": f"--plainnet_struct '{structure_str}'"},
        {"name": "num_classes", "arg": f"--num_classes {num_classes}"},
        {"name": "epochs", "arg": f"--epochs {epochs}"},
    ]
    if max_iters is not None:
        app_args.append({"name": "max_iters", "arg": f"--max_iters {max_iters}"})
    if batch_size is not None:
        app_args.append({"name": "batch_per_gpu", "arg": f"--batch_size_per_gpu {batch_size}"})
    if workers is not None:
        app_args.append({"name": "workers", "arg": f"--workers_per_gpu {workers}"})
    if lr is not None:
        app_args.append({"name": "lr", "arg": f"--lr_per_256 {lr}"})
    if warmup is not None:
        app_args.append({"name": "warmup", "arg": f"--warmup {warmup}"})
    if resume_from is not None:
        app_args.append({"name": "resume_from", "arg": f"--resume_from {resume_from}"})

    return {
        "name": name,
        "appId": settings.tapis_app_id,
        "appVersion": settings.tapis_app_version,
        # Attribution independent of our own database -- so a job's
        # submitter is visible from Tapis's own records too, not only ours.
        "description": f"FNAS-LCD training ({num_classes} classes)"
                       + (f" -- submitted via fnas-lcd by {submitted_by}" if submitted_by else ""),
        "maxMinutes": max_minutes or settings.tapis_max_minutes,
        "parameterSet": {"appArgs": app_args},
    }


def submit_training(token: str, **kwargs) -> str:
    """Submit a training job (see build_job_body) as the user whose token
    this is. Returns the Tapis job UUID."""
    return _call("submitJob", token, **build_job_body(**kwargs)).uuid


def submit_upload(token: str, *, source_url: str, name: str,
                  uploaded_by: Optional[str] = None) -> str:
    """Submit the job that copies one dataset archive onto Expanse: Tapis
    downloads it from `source_url` into the job's folder, where the job keeps
    it. Returns the job UUID, which then names the dataset's folder."""
    return _call("submitJob", token, **{
        "name": name,
        "appId": settings.tapis_upload_app_id,
        "appVersion": settings.tapis_upload_app_version,
        "description": "FNAS-LCD dataset upload"
                       + (f" -- uploaded via fnas-lcd by {uploaded_by}" if uploaded_by else ""),
        "fileInputs": [{"name": "archive", "sourceUrl": source_url}],
    }).uuid


def submit_delete(token: str, *, upload_job_uuid: str, name: str) -> str:
    """Submit the job that deletes one uploaded dataset from Expanse. The job
    deletes only a dataset that the same Tapis user uploaded. Returns the job
    UUID."""
    if not re.fullmatch(_JOB_UUID, upload_job_uuid):
        raise ValueError(f"not an upload job id: {upload_job_uuid!r}")
    return _call("submitJob", token, **{
        "name": name,
        "appId": settings.tapis_upload_app_id,
        "appVersion": settings.tapis_upload_app_version,
        "description": f"FNAS-LCD dataset delete ({upload_job_uuid})",
        "parameterSet": {"appArgs": [{"name": "mode", "arg": f"delete {upload_job_uuid}"}]},
    }).uuid


# ── monitor ────────────────────────────────────────────────────────────────

def get_status(token: str, uuid: str) -> str:
    return _call("getJobStatus", token, jobUuid=uuid).status


def get_last_message(token: str, uuid: str) -> str:
    try:
        return _call("getJob", token, jobUuid=uuid).lastMessage or ""
    except Exception:  # noqa: BLE001 - diagnostics only
        return ""


def cancel(token: str, uuid: str) -> None:
    _call("cancelJob", token, jobUuid=uuid)


# How a job ended without finishing (ending).
TIME_LIMIT = "time limit"    # Slurm stopped it at its time limit
NOT_STARTED = "not started"  # it never reached Slurm, e.g. Expanse refused it

# The end of the line Slurm writes into a job's log when it stops the job at
# its time limit, e.g. "slurmstepd: error: *** JOB 56253781 ON exp-4-57
# CANCELLED AT 2026-12-06T05:00:02 DUE TO TIME LIMIT ***".
_SLURM_TIME_LIMIT = b"DUE TO TIME LIMIT ***"


def ending(uuid: str, username: str, stop: Optional[threading.Event] = None) -> Optional[str]:
    """How a job that ended without finishing ended, read with its owner's
    newest token: TIME_LIMIT if Slurm stopped it at its time limit, or
    NOT_STARTED if Tapis never got a Slurm job id for it, as when Expanse's
    scheduler refuses a job. None for any other ending, or if Tapis refuses
    to say, or if `stop` is set first.

    Tapis marks a job that Slurm stopped at its time limit with the condition
    SCHEDULER_TIMEOUT, but it can lose that mark when its own handling of the
    job is interrupted after Slurm stopped it. Slurm's line in the job's log
    (_SLURM_TIME_LIMIT) still says so then."""
    try:
        job = _until_answered(username, lambda token: _call("getJob", token, jobUuid=uuid),
                              f"say how job {uuid} ended", stop)
        if job is None:
            return None
        if getattr(job, "condition", None) == "SCHEDULER_TIMEOUT":
            return TIME_LIMIT
        if not getattr(job, "remoteJobId", None):
            return NOT_STARTED
        log = read_output(uuid, username, LOG_FILE, stop)
    except Exception:  # noqa: BLE001
        return None
    return TIME_LIMIT if log and _SLURM_TIME_LIMIT in log else None


# Refusals in a row (e.g. the job doesn't exist) after which a job counts as lost.
_MAX_STATUS_FAILURES = 5


def watch(uuid: str, username: str, done: Callable[[str], bool] = TERMINAL_STATES.__contains__,
          stop: Optional[threading.Event] = None,
          on_state: Optional[Callable[[str], None]] = None) -> Optional[str]:
    """Check a job's state with its owner's newest token until `done(state)`,
    and return that state; `on_state(state)`, if given, is called after each
    check. Queue waits can be long, so this has no timeout of its own -- the
    job's own time limit bounds it.

    When the owner's token has expired, this waits for them to open
    FNAS-LCD again (user_tokens.wait_for), and while Tapis can't answer, for
    it to answer again (_until_answered). Returns None if `stop` is set
    first. Raises if Tapis refuses several times in a row.
    """
    stop = stop or threading.Event()
    failures = 0
    while True:
        try:
            state = _until_answered(username, lambda token: get_status(token, uuid),
                                    f"say how job {uuid} is doing", stop)
            failures = 0
        except Exception:  # noqa: BLE001
            failures += 1
            if failures >= _MAX_STATUS_FAILURES:
                raise
            state = None
        if state is not None and on_state is not None:
            on_state(state)
        if state is not None and done(state):
            return state
        if stop.wait(settings.tapis_poll_seconds):
            return None


# ── outputs ────────────────────────────────────────────────────────────────

def _output_names(token: str, uuid: str) -> list[str]:
    """Names of the files in a job's output folder."""
    # The API path is /output/list/{outputPath} and outputPath must end
    # with '/'; it is relative to the job's output directory.
    listing = _call("getJobOutputList", token, jobUuid=uuid, outputPath="/")
    return [getattr(f, "name", str(f)) for f in listing]


def _download(token: str, uuid: str, name: str, **options) -> bytes:
    data = _call("getJobOutputDownload", token, jobUuid=uuid, outputPath=name, **options)
    return data.encode() if isinstance(data, str) else data


def read_output(uuid: str, username: str, name: str,
                stop: Optional[threading.Event] = None) -> Optional[bytes]:
    """A file from an ended job's output folder, read with its owner's newest
    token. None if the job left no such file, as a listing of the folder
    shows, or if `stop` is set first. While Tapis can't read the folder, e.g.
    during an outage of its Files service, this waits (_until_answered)."""
    def read(token: str) -> Optional[bytes]:
        if name not in _output_names(token, uuid):
            return None
        return _download(token, uuid, name)
    return _until_answered(username, read, f"read {name} of job {uuid}", stop)


def download_output(token: str, uuid: str, name: str) -> Optional[bytes]:
    """Fetch one output file for diagnostics: None if it is absent or unreadable."""
    try:
        return _download(token, uuid, name)
    except Exception:  # noqa: BLE001
        return None


def _epochs_from(data: Optional[bytes]) -> Optional[int]:
    """How many epochs a training has done, from the trainer's EPOCHS_FILE
    of one Expanse job: up to the last epoch it lists. None if it lists none."""
    lines = (data or b"").decode(errors="replace").strip().splitlines()[1:]  # after the header
    try:
        return int(lines[-1].split(",")[0]) + 1 if lines else None  # epochs count from 0
    except ValueError:
        return None


def epochs_done(uuid: str, username: str, stop: Optional[threading.Event] = None) -> Optional[int]:
    """How many epochs a training had finished when its Expanse job ended:
    the last epoch in the trainer's EPOCHS_FILE, which lists the epochs that
    job trained (see read_output). None if it trained none, or if `stop` is
    set first."""
    return _epochs_from(read_output(uuid, username, EPOCHS_FILE, stop))


def epochs_so_far(token: str, uuid: str) -> Optional[int]:
    """How many epochs a training has done while its Expanse job is still
    running, from the same file, for the progress shown on the job page.
    None if that can't be read now, e.g. before the job's first epoch ends."""
    try:
        return _epochs_from(_download(token, uuid, EPOCHS_FILE, allowIfRunning="true"))
    except Exception:  # noqa: BLE001 - progress only
        return None


def failure_detail(uuid: str, username: str, state: str, log_chars: int = 2000) -> str:
    """Why a job ended without finishing: Tapis's last message plus the end
    of the job's log, read with its owner's newest token."""
    token = user_tokens.wait_for(username)
    detail = get_last_message(token, uuid) or state
    log = download_output(token, uuid, LOG_FILE)
    if log:
        detail += "\n" + log.decode(errors="replace")[-log_chars:]
    return detail
