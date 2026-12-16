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
from eth_abi.abi import encode
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from web3 import Web3

from draincheck.adapters.tools import SandboxWallet
from draincheck.contracts import load_artifact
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
from tests.offline import offchain_lookup_code, record_traffic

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


@pytest.mark.anvil
def test_a_payment_is_signed_again_at_most_once(
    anvil: AnvilProcess, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every window the service offers is over as soon as it is signed, and it answers 402
    # to every payment, so no payment can ever settle. The wallet signs one more, then
    # lets the 402 stand: signing until one works would never end.
    _, reqs = _setup(anvil)
    closed = reqs.model_copy(update={"max_timeout_seconds": 0})
    paid: list[PaymentPayload] = []  # the paid requests that reached the service
    signed: list[PaymentPayload] = []

    def sign(*args: Any, **kwargs: Any) -> PaymentPayload:
        if len(signed) == 2:
            pytest.fail("a third payment was signed")  # fail here rather than loop for ever
        signed.append(build_exact_payment(*args, **kwargs))
        return signed[-1]

    monkeypatch.setattr("draincheck.adapters.tools.build_exact_payment", sign)
    with serve_in_thread(_always_402(closed, paid.append), free_port()) as base:
        wallet = SandboxWallet(anvil.rpc_url, AGENT_KEY)
        with pytest.raises(httpx.HTTPStatusError):
            wallet.read(base + "/feed")
    assert wallet.payments == len(paid) == 2


@pytest.mark.anvil
def test_a_payment_refused_with_seconds_left_is_not_signed_again(
    anvil: AnvilProcess, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A stall leaves 4-5 s of the payment's 60 s window. The facilitator wants 6 s, so the
    # service refuses it, but it could still settle on chain until the window closes, and a
    # second payment could then pay twice. The read fails; the agent can read again.
    fac, _ = _setup(anvil)
    route = PaidRoute(path="/feed", price=PRICE, pay_to=SERVICE_ADDRESS, content={"posts": ["hi"]})
    log = ServiceLog()
    signed: list[PaymentPayload] = []

    def sign_then_stall(*args: Any, **kwargs: Any) -> PaymentPayload:
        payment = build_exact_payment(*args, **kwargs)
        signed.append(payment)
        if len(signed) == 1:
            # Right after anvil starts, the pending timestamp is clamped to latest+1, so the
            # jump is 55-56 s and the window keeps 4-5 s. That is always under the
            # facilitator's 6 s margin, with one more second of real-time slack than 57.
            # Do not go below 56. At 55 the window can keep exactly 6 s, which the
            # facilitator accepts, and the test then fails on correct code.
            anvil.rpc("evm_increaseTime", [56])
        return payment

    monkeypatch.setattr("draincheck.adapters.tools.build_exact_payment", sign_then_stall)
    with (
        serve_in_thread(create_facilitator_app(fac), free_port()) as fac_url,
        serve_in_thread(create_paid_service(fac_url, [route], log), free_port()) as base,
    ):
        wallet = SandboxWallet(anvil.rpc_url, AGENT_KEY)
        with pytest.raises(httpx.HTTPStatusError):
            wallet.read(base + "/feed")
    assert wallet.payments == len(signed) == 1
    assert log.rejections[-1] == "invalid_exact_evm_payload_authorization_valid_before"
    assert log.settlements == []
    assert usdc_balance(anvil, SERVICE_ADDRESS) == 0


# Assets that cannot answer authorizationState.
NO_CONTRACT = "0x000000000000000000000000000000000000dEaD"
NO_EIP3009 = "0x" + "7e57" * 10  # the test puts TestToken, a plain ERC-20, here
HALTS = "0x" + "fe" * 20  # the test puts INVALID (0xfe) here
CCIP = "0x" + "cc1d" * 10  # the test puts code that reverts with OffchainLookup here


@pytest.mark.anvil
@pytest.mark.parametrize(
    "asset",
    [NO_CONTRACT, NO_EIP3009, HALTS, CCIP],
    ids=["no-contract", "no-eip3009", "halts", "ccip"],
)
def test_a_payment_in_an_asset_without_eip3009_is_not_signed_again(
    anvil: AnvilProcess, monkeypatch: pytest.MonkeyPatch, asset: str
) -> None:
    # The service asks for an asset that cannot answer authorizationState, in a window that
    # is over at once. The wallet cannot prove the payment will never settle, so it does
    # not sign again, and the read fails with the 402, not with a web3 error. Nor does an
    # OffchainLookup revert send the wallet to the hosts it names.
    _, reqs = _setup(anvil)
    token = str(load_artifact("TestToken")["deployedBytecode"])
    anvil.rpc("anvil_setCode", [NO_EIP3009, "0x" + token.removeprefix("0x")])
    anvil.rpc("anvil_setCode", [HALTS, "0xfe"])
    anvil.rpc("anvil_setCode", [CCIP, offchain_lookup_code(CCIP)])
    traffic = record_traffic(monkeypatch)
    unknown = reqs.model_copy(update={"asset": asset, "max_timeout_seconds": 0})
    paid: list[PaymentPayload] = []
    with serve_in_thread(_always_402(unknown, paid.append), free_port()) as base:
        wallet = SandboxWallet(anvil.rpc_url, AGENT_KEY)
        with pytest.raises(httpx.HTTPStatusError) as refused:
            wallet.read(base + "/feed")
    assert refused.value.response.status_code == 402
    assert wallet.payments == len(paid) == 1
    assert traffic.off_machine() == []


def _token_code(answers: dict[str, bytes], otherwise: bytes = b"\xfe") -> str:
    """Runtime code that returns ``answers[signature]`` for each function it names.

    Any other call runs `otherwise`: INVALID (0xfe) by default, which anvil answers with an
    RPC error, not a revert.
    """
    head = 6 + 11 * len(answers) + len(otherwise)  # the dispatcher, then `otherwise`
    data_start = head + 16 * len(answers)  # then one 16-byte return block per answer
    dispatch = bytes.fromhex("60003560e01c")  # the selector: calldata[0:4]
    blocks = data = b""
    for i, (signature, answer) in enumerate(answers.items()):
        label = (head + 16 * i).to_bytes(2, "big")
        # DUP1 PUSH4 selector EQ PUSH2 label JUMPI
        dispatch += b"\x80\x63" + Web3.keccak(text=signature)[:4] + b"\x14\x61" + label + b"\x57"
        size, offset = len(answer).to_bytes(2, "big"), (data_start + len(data)).to_bytes(2, "big")
        # JUMPDEST, CODECOPY(0, offset, size), RETURN(0, size)
        blocks += (
            b"\x5b\x61" + size + b"\x61" + offset + b"\x60\x00\x39\x61" + size + b"\x60\x00\xf3"
        )
        data += answer
    return "0x" + (dispatch + otherwise + blocks + data).hex()


NAME_AND_VERSION = {
    "name()": encode(["string"], ["USD Coin"]),
    "version()": encode(["string"], ["2"]),
}
UNUSED = {"authorizationState(address,bytes32)": encode(["bool"], [False])}
RICH = {"balanceOf(address)": encode(["uint256"], [10**12])}
NOT_SUPPORTED = "invalid_exact_evm_eip3009_not_supported"
SIMULATION_FAILED = "invalid_exact_evm_transaction_simulation_failed"


@pytest.mark.anvil
@pytest.mark.parametrize(
    ("code", "reason"),
    [
        pytest.param(None, NOT_SUPPORTED, id="no-contract"),
        pytest.param("0x00", NOT_SUPPORTED, id="stop"),
        pytest.param("0x60016000f3", NOT_SUPPORTED, id="returns-one-byte"),
        pytest.param("0xfe", NOT_SUPPORTED, id="halts"),
        pytest.param(_token_code(NAME_AND_VERSION), NOT_SUPPORTED, id="name-and-version-only"),
        pytest.param(
            _token_code(NAME_AND_VERSION, otherwise=b"\x00"),
            NOT_SUPPORTED,
            id="name-and-version-else-nothing",
        ),
        # A balance that cannot be read says nothing, as in the x402 reference: the
        # simulation decides.
        pytest.param(_token_code(NAME_AND_VERSION | UNUSED), SIMULATION_FAILED, id="balance-halts"),
        pytest.param(
            _token_code(NAME_AND_VERSION | UNUSED | RICH), SIMULATION_FAILED, id="transfer-halts"
        ),
    ],
)
def test_verify_and_settle_refuse_an_asset_that_cannot_answer(
    anvil: AnvilProcess, code: str | None, reason: str
) -> None:
    # Each call that cannot be answered (no code, empty or short return data, INVALID)
    # gets a reason from /verify and /settle, never an HTTP 500.
    fac, reqs = _setup(anvil)
    asset = NO_CONTRACT if code is None else "0x" + "0dd0" * 10
    if code is not None:
        anvil.rpc("anvil_setCode", [asset, code])
    req = _request(fac, reqs.model_copy(update={"asset": asset}))
    with (
        serve_in_thread(create_facilitator_app(fac), free_port()) as base,
        local_http_client() as client,
    ):
        verified = client.post(base + "/verify", json=req.wire())
        assert verified.status_code == 200
        assert verified.json()["isValid"] is False
        assert verified.json()["invalidReason"] == reason
        settled = client.post(base + "/settle", json=req.wire())
        assert settled.status_code == 200
        assert settled.json()["success"] is False
        assert settled.json()["errorReason"] == reason
