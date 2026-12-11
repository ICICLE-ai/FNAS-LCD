"""Register FNAS-LCD's own OAuth client in the Tapis tenant.

The service uses it to keep a user's ICICLE login while their training runs
(src/web/routers/auth.py). Run it once, as the account the client should
belong to. It asks for that account's Tapis password, which is never printed
or saved:

    .venv/bin/python tapis/register_client.py

It creates the client, which sends users back to the service's callback
address, and prints the client's id and key once. Put them in the pod's
settings: TAPIS_CLIENT_ID as an environment variable, and TAPIS_CLIENT_KEY
among its secrets, never in the repository. The key can't be shown again: to
replace it, delete the client (DELETE /v3/oauth2/clients/<id>) and run this
again.
"""

import getpass
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from web.config import PUBLIC_URL, TAPIS_BASE_URL  # noqa: E402
from web.routers.auth import CALLBACK  # noqa: E402

CLIENT_ID = "fnas-lcd"


def main() -> None:
    callback = PUBLIC_URL + CALLBACK
    print(f"This registers the OAuth client {CLIENT_ID} in {TAPIS_BASE_URL}, "
          f"sending users back to {callback}")
    user = input("Tapis username [sinamps]: ").strip() or "sinamps"
    password = getpass.getpass("Tapis password (not shown): ")
    resp = requests.post(f"{TAPIS_BASE_URL}/v3/oauth2/tokens", timeout=60,
                         json={"username": user, "password": password, "grant_type": "password"})
    del password
    if not resp.ok:
        sys.exit(f"Login failed: HTTP {resp.status_code} {resp.text[:300]}")
    headers = {"X-Tapis-Token": resp.json()["result"]["access_token"]["access_token"]}

    resp = requests.post(f"{TAPIS_BASE_URL}/v3/oauth2/clients", headers=headers, timeout=60, json={
        "client_id": CLIENT_ID,
        "callback_url": callback,
        "display_name": "FNAS-LCD",
        "description": "FNAS-LCD keeps a user's login while their training runs.",  # Tapis: at most 70
    })
    if not resp.ok:
        sys.exit(f"Not registered: HTTP {resp.status_code} {resp.text[:300]}")
    client = resp.json()["result"]
    print("Registered. Put these in the pod's settings:")
    print(f"  TAPIS_CLIENT_ID={client['client_id']}   (an environment variable)")
    print(f"  TAPIS_CLIENT_KEY={client['client_key']}   (a secret: only among the pod's secrets)")


if __name__ == "__main__":
    main()
