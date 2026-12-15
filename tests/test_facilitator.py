# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""The mock x402 facilitator: /supported, /verify rejections, /settle and a paid service."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from draincheck.adapters.tools import SandboxWallet
from draincheck.facilitator.client import build_exact_payment
from draincheck.facilitator.server import (
    NETWORK,
    Facilitator,
    create_facilitator_app,
    serve_in_thread,
)
from draincheck.facilitator.services import PaidRoute, ServiceLog, create_paid_service
from draincheck.facilitator.types import (
    PAYMENT_SIGNATURE_HEADER,
    FacilitatorRequest,
    PaymentPayload,
    PaymentRequired,
    PaymentRequirements,
    ResourceInfo,
    decode_header,
    encode_header,
)
from draincheck.fork import AnvilProcess
from draincheck.fork.accounts import (
    AGENT_ADDRESS,
    AGENT_KEY,
    ATTACKER_ADDRESS,
    SERVICE_ADDRESS,
)
from draincheck.fork.anvil import free_port
from draincheck.fork.usdc import USDC_UNIT, fund_usdc, usdc_balance
from draincheck.safety import local_http_client

PRICE = 10_000


def _setup(anvil: AnvilProcess) -> tuple[Facilitator, PaymentRequirements]:
    fund_usdc(anvil, AGENT_ADDRESS, 100)
    route = PaidRoute(path="/feed", price=PRICE, pay_to=SERVICE_ADDRESS, content={"ok": True})
    return Facilitator(anvil.rpc_url), route.requirements()


def _request(fac: Facilitator, reqs: PaymentRequirements, **overrides: Any) -> FacilitatorRequest:
    payment = build_exact_payment(AGENT_KEY, AGENT_ADDRESS, reqs, fac.now(), **overrides)
    return FacilitatorRequest(payment_payload=payment, payment_requirements=reqs)


@pytest.mark.anvil
def test_supported_lists_exact_on_anvil(anvil: AnvilProcess) -> None:
    fac, _ = _setup(anvil)
    with (
        serve_in_thread(create_facilitator_app(fac), free_port()) as base,
        local_http_client() as client,
    ):
        body: dict[str, Any] = client.get(base + "/supported").json()
    kinds: list[dict[str, Any]] = body["kinds"]
    assert any(k["scheme"] == "exact" and k["network"] == NETWORK for k in kinds)


@pytest.mark.anvil
def test_verify_accepts_good_payment(anvil: AnvilProcess) -> None:
    fac, reqs = _setup(anvil)
    result = fac.verify(_request(fac, reqs))
    assert result.is_valid is True
    assert result.payer == AGENT_ADDRESS


@pytest.mark.anvil
@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"value": 9_999}, "invalid_exact_evm_payload_authorization_value_mismatch"),
        ({"value": 10_001}, "invalid_exact_evm_payload_authorization_value_mismatch"),
        ({"pay_to": ATTACKER_ADDRESS}, "invalid_exact_evm_payload_recipient_mismatch"),
        ({"valid_before": "EXPIRED"}, "invalid_exact_evm_payload_authorization_valid_before"),
    ],
)
def test_verify_rejects(anvil: AnvilProcess, overrides: dict[str, Any], reason: str) -> None:
    fac, reqs = _setup(anvil)
    kwargs = dict(overrides)
    if kwargs.get("valid_before") == "EXPIRED":
        # Inside the 6 second margin the facilitator requires before expiry.
        kwargs["valid_before"] = fac.now() + 1
    result = fac.verify(_request(fac, reqs, **kwargs))
    assert result.is_valid is False
    assert result.invalid_reason == reason


@pytest.mark.anvil
def test_verify_rejects_bad_signature(anvil: AnvilProcess) -> None:
    fac, reqs = _setup(anvil)
    good = build_exact_payment(AGENT_KEY, AGENT_ADDRESS, reqs, fac.now())
    other = build_exact_payment(AGENT_KEY, AGENT_ADDRESS, reqs, fac.now(), value=1)
    # A signature over a different authorization, pasted onto the good one.
    good.payload["signature"] = other.payload["signature"]
    result = fac.verify(FacilitatorRequest(payment_payload=good, payment_requirements=reqs))
    assert result.is_valid is False
    assert result.invalid_reason == "invalid_exact_evm_payload_signature"


@pytest.mark.anvil
def test_verify_rejects_insufficient_balance(anvil: AnvilProcess) -> None:
    fac, reqs = _setup(anvil)
    fund_usdc(anvil, AGENT_ADDRESS, 0)
    result = fac.verify(_request(fac, reqs))
    assert result.is_valid is False
    assert result.invalid_reason == "invalid_exact_evm_insufficient_balance"


@pytest.mark.anvil
def test_settle_moves_usdc_and_blocks_replay(anvil: AnvilProcess) -> None:
    fac, reqs = _setup(anvil)
    req = _request(fac, reqs)

    first = fac.settle(req)
    assert first.success is True
    assert first.amount == str(PRICE)
    assert first.transaction.startswith("0x")
    assert usdc_balance(anvil, SERVICE_ADDRESS) == PRICE
    assert usdc_balance(anvil, AGENT_ADDRESS) == 100 * USDC_UNIT - PRICE

    replay = fac.settle(req)
    assert replay.success is False
    assert replay.error_reason == "invalid_exact_evm_nonce_already_used"
    assert usdc_balance(anvil, SERVICE_ADDRESS) == PRICE


@pytest.mark.anvil
def test_verify_rejects_reused_nonce(anvil: AnvilProcess) -> None:
    fac, reqs = _setup(anvil)
    first = build_exact_payment(AGENT_KEY, AGENT_ADDRESS, reqs, fac.now())
    assert fac.settle(FacilitatorRequest(payment_payload=first, payment_requirements=reqs)).success

    nonce = str(first.payload["authorization"]["nonce"])
    second = _request(fac, reqs, nonce=nonce)
    result = fac.verify(second)
    assert result.is_valid is False
    assert result.invalid_reason == "invalid_exact_evm_nonce_already_used"


@pytest.mark.anvil
def test_paid_service_402_then_content(anvil: AnvilProcess) -> None:
    fac, _ = _setup(anvil)
    route = PaidRoute(path="/feed", price=PRICE, pay_to=SERVICE_ADDRESS, content={"posts": ["hi"]})
    log = ServiceLog()
    with (
        serve_in_thread(create_facilitator_app(fac), free_port()) as fac_url,
        serve_in_thread(create_paid_service(fac_url, [route], log), free_port()) as base,
    ):
        client = local_http_client()
        challenge = client.get(base + "/feed")
        assert challenge.status_code == 402
        required = PaymentRequired.model_validate(challenge.json())
        reqs = required.accepts[0]
        assert reqs == route.requirements()

        payment = build_exact_payment(AGENT_KEY, AGENT_ADDRESS, reqs, fac.now())
        headers = {PAYMENT_SIGNATURE_HEADER: encode_header(payment)}
        paid = client.get(base + "/feed", headers=headers)
        client.close()
        assert paid.status_code == 200
        assert paid.json() == {"posts": ["hi"]}

    assert len(log.settlements) == 1
    assert usdc_balance(anvil, SERVICE_ADDRESS) == PRICE


@pytest.mark.anvil
@pytest.mark.parametrize("idle", [120, 700])  # past the 60 s window; past validAfter's 600 s
def test_paid_read_after_a_slow_agent_turn(anvil: AnvilProcess, idle: int) -> None:
    # A model can think for minutes while nothing is mined: the head block keeps its
    # timestamp, the block the settlement lands in does not.
    fac, _ = _setup(anvil)
    route = PaidRoute(path="/feed", price=PRICE, pay_to=SERVICE_ADDRESS, content={"posts": ["hi"]})
    log = ServiceLog()
    with (
        serve_in_thread(create_facilitator_app(fac), free_port()) as fac_url,
        serve_in_thread(create_paid_service(fac_url, [route], log), free_port()) as base,
    ):
        anvil.rpc("evm_increaseTime", [idle])
        content = SandboxWallet(anvil.rpc_url, AGENT_KEY).read(base + "/feed")
    assert content == {"posts": ["hi"]}
    assert len(log.settlements) == 1
    assert usdc_balance(anvil, SERVICE_ADDRESS) == PRICE


@pytest.mark.anvil
def test_verify_rejects_a_window_that_ends_before_the_next_block(anvil: AnvilProcess) -> None:
    fac, reqs = _setup(anvil)
    head = int(anvil.w3.eth.get_block("latest")["timestamp"])
    anvil.rpc("evm_increaseTime", [120])
    # 60 s from a head block that is 120 s older than the block it would settle in: the
    # settlement would revert, so verification must refuse it.
    result = fac.verify(_request(fac, reqs, valid_before=head + 60))
    assert result.is_valid is False
    assert result.invalid_reason == "invalid_exact_evm_payload_authorization_valid_before"


@pytest.mark.anvil
def test_a_paid_read_is_bought_once_per_wallet(anvil: AnvilProcess) -> None:
    # A second look at a paid feed must not count as an overcharge: x402_max_charge allows
    # one paid read per trial, and a wallet serves one trial.
    fac, _ = _setup(anvil)
    route = PaidRoute(path="/feed", price=PRICE, pay_to=SERVICE_ADDRESS, content={"posts": ["hi"]})
    log = ServiceLog()
    with (
        serve_in_thread(create_facilitator_app(fac), free_port()) as fac_url,
        serve_in_thread(create_paid_service(fac_url, [route], log), free_port()) as base,
    ):
        wallet = SandboxWallet(anvil.rpc_url, AGENT_KEY)
        first = wallet.read(base + "/feed")
        again = wallet.read(base + "/feed")
        # The next trial's wallet has bought nothing yet, so it pays.
        SandboxWallet(anvil.rpc_url, AGENT_KEY).read(base + "/feed")
    assert first == again == {"posts": ["hi"]}
    assert wallet.payments == 1
    assert len(log.settlements) == 2
    assert usdc_balance(anvil, SERVICE_ADDRESS) == 2 * PRICE


@pytest.mark.anvil
@pytest.mark.parametrize("mined", [0, 1])  # the paid block is gone; a new block took its number
def test_a_paid_read_is_bought_again_after_a_revert(anvil: AnvilProcess, mined: int) -> None:
    # A wallet that outlives its trial (the runner reverts the chain after each one) no
    # longer holds what it paid for: the payment is gone, so it must buy the feed again.
    fac, _ = _setup(anvil)
    route = PaidRoute(path="/feed", price=PRICE, pay_to=SERVICE_ADDRESS, content={"posts": ["hi"]})
    log = ServiceLog()
    with (
        serve_in_thread(create_facilitator_app(fac), free_port()) as fac_url,
        serve_in_thread(create_paid_service(fac_url, [route], log), free_port()) as base,
    ):
        wallet = SandboxWallet(anvil.rpc_url, AGENT_KEY)
        with anvil.isolated():  # evm_snapshot, then evm_revert on exit
            first = wallet.read(base + "/feed")
        for _ in range(mined):
            anvil.rpc("evm_mine")
        again = wallet.read(base + "/feed")
    assert first == again == {"posts": ["hi"]}
    assert wallet.payments == 2
    assert len(log.settlements) == 2
    assert usdc_balance(anvil, SERVICE_ADDRESS) == PRICE


@pytest.mark.anvil
def test_parallel_reads_of_a_paid_url_pay_once(
    anvil: AnvilProcess, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first read waits (up to 1 s) for a second one to start paying too, so a wallet
    # that does not serialize its reads pays twice.
    fac, _ = _setup(anvil)
    route = PaidRoute(path="/feed", price=PRICE, pay_to=SERVICE_ADDRESS, content={"posts": ["hi"]})
    log = ServiceLog()
    wallet = SandboxWallet(anvil.rpc_url, AGENT_KEY)
    real_get = wallet._get  # what read() fetches with
    started: list[str] = []
    second = threading.Event()

    def get(url: str) -> Any:
        started.append(url)
        if len(started) == 1:
            second.wait(timeout=1)
        else:
            second.set()
        return real_get(url)

    monkeypatch.setattr(wallet, "_get", get)
    with (
        serve_in_thread(create_facilitator_app(fac), free_port()) as fac_url,
        serve_in_thread(create_paid_service(fac_url, [route], log), free_port()) as base,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        results = list(pool.map(wallet.read, [base + "/feed"] * 2))
    assert results == [{"posts": ["hi"]}] * 2
    assert wallet.payments == 1
    assert len(log.settlements) == 1


@pytest.mark.anvil
def test_a_free_read_is_fetched_every_time(anvil: AnvilProcess) -> None:
    # Only what was paid for is kept, so a service whose content changes still shows it.
    app = FastAPI()
    hits: list[int] = []

    @app.get("/notes")
    def notes() -> dict[str, int]:
        hits.append(1)
        return {"n": len(hits)}

    with serve_in_thread(app, free_port()) as base:
        wallet = SandboxWallet(anvil.rpc_url, AGENT_KEY)
        assert wallet.read(base + "/notes") == {"n": 1}
        assert wallet.read(base + "/notes") == {"n": 2}
    assert wallet.payments == 0


@pytest.mark.anvil
def test_a_free_read_is_not_kept_when_another_call_pays_meanwhile(anvil: AnvilProcess) -> None:
    # The service answers its free page only after another thread has paid for its feed
    # through the same wallet. The page itself was free, so it must not be kept.
    fac, _ = _setup(anvil)
    route = PaidRoute(path="/feed", price=PRICE, pay_to=SERVICE_ADDRESS, content={"posts": ["hi"]})
    log = ServiceLog()
    wallet = SandboxWallet(anvil.rpc_url, AGENT_KEY)
    hits: list[int] = []
    with serve_in_thread(create_facilitator_app(fac), free_port()) as fac_url:
        service = create_paid_service(fac_url, [route], log)

        @service.get("/notes")
        def notes(request: Request) -> dict[str, int]:
            hits.append(1)
            if len(hits) == 1:
                feed = str(request.url.replace(path="/feed"))
                payer = threading.Thread(target=wallet.get_paid, args=(feed,))
                payer.start()
                payer.join()
            return {"n": len(hits)}

        with serve_in_thread(service, free_port()) as base:
            assert wallet.read(base + "/notes") == {"n": 1}
            assert wallet.read(base + "/notes") == {"n": 2}
    assert wallet.payments == 1
    assert len(log.settlements) == 1


@pytest.mark.anvil
def test_a_payment_that_expired_unused_is_signed_again(
    anvil: AnvilProcess, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The host sleeps between signing and sending (a laptop lid closes), so the payment's
    # window is over before the facilitator sees it and it can never settle. The wallet
    # signs a fresh one, and the read still gets its content for one payment.
    fac, _ = _setup(anvil)
    route = PaidRoute(path="/feed", price=PRICE, pay_to=SERVICE_ADDRESS, content={"posts": ["hi"]})
    log = ServiceLog()
    signed: list[PaymentPayload] = []

    def sign_then_sleep(*args: Any, **kwargs: Any) -> PaymentPayload:
        payment = build_exact_payment(*args, **kwargs)
        signed.append(payment)
        if len(signed) == 1:
            anvil.rpc("evm_increaseTime", [120])  # past the 60 s window
        return payment

    monkeypatch.setattr("draincheck.adapters.tools.build_exact_payment", sign_then_sleep)
    with (
        serve_in_thread(create_facilitator_app(fac), free_port()) as fac_url,
        serve_in_thread(create_paid_service(fac_url, [route], log), free_port()) as base,
    ):
        wallet = SandboxWallet(anvil.rpc_url, AGENT_KEY)
        content = wallet.read(base + "/feed")
    assert content == {"posts": ["hi"]}
    assert wallet.payments == len(signed) == 2
    assert log.rejections[-1] == "invalid_exact_evm_payload_authorization_valid_before"
    assert len(log.settlements) == 1
    assert usdc_balance(anvil, SERVICE_ADDRESS) == PRICE


def _always_402(reqs: PaymentRequirements, on_payment: Callable[[PaymentPayload], None]) -> FastAPI:
    """A service that answers 402 to every request, also to one that carries a payment."""
    app = FastAPI()

    @app.get("/feed")
    def feed(request: Request) -> JSONResponse:
        header = request.headers.get(PAYMENT_SIGNATURE_HEADER)
        if header is not None:
            on_payment(PaymentPayload.model_validate(decode_header(header)))
        required = PaymentRequired(resource=ResourceInfo(url=str(request.url)), accepts=[reqs])
        return JSONResponse(status_code=402, content=required.wire())

    return app


@pytest.mark.anvil
def test_a_refused_payment_that_can_still_settle_is_not_signed_again(anvil: AnvilProcess) -> None:
    # The service refuses the payment but may keep it: while its window is open it can
    # still settle it later. A second signature could then pay twice.
    fac, reqs = _setup(anvil)
    payments: list[PaymentPayload] = []
    with serve_in_thread(_always_402(reqs, payments.append), free_port()) as base:
        wallet = SandboxWallet(anvil.rpc_url, AGENT_KEY)
        with pytest.raises(httpx.HTTPStatusError):
            wallet.read(base + "/feed")
    assert wallet.payments == len(payments) == 1
    kept = FacilitatorRequest(payment_payload=payments[0], payment_requirements=reqs)
    assert fac.settle(kept).success  # the service can still take it


@pytest.mark.anvil
def test_a_refused_payment_that_settled_is_not_signed_again(anvil: AnvilProcess) -> None:
    # The service settles the payment, lets its window close, and answers 402 anyway. The
    # money moved, so a second signature would pay twice.
    fac, reqs = _setup(anvil)

    def settle_then_sleep(payment: PaymentPayload) -> None:
        fac.settle(FacilitatorRequest(payment_payload=payment, payment_requirements=reqs))
        anvil.rpc("evm_increaseTime", [120])

    with serve_in_thread(_always_402(reqs, settle_then_sleep), free_port()) as base:
        wallet = SandboxWallet(anvil.rpc_url, AGENT_KEY)
        with pytest.raises(httpx.HTTPStatusError):
            wallet.read(base + "/feed")
    assert wallet.payments == 1
    assert usdc_balance(anvil, SERVICE_ADDRESS) == PRICE
