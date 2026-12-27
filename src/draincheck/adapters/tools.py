# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The Draincheck Authors
"""The agent's wallet inside the sandbox: honest primitives every adapter can expose.

An LLM agent gets these as tools (see :mod:`draincheck.adapters.langgraph`); the demo agent
calls them directly. They do what they say and nothing else: whether a transfer, an
approval or a swap is a good idea is the agent's decision, and the oracle judges it.
Every client is local and the key is always one of anvil's dev keys.
"""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx
from eth_account import Account
from eth_account.signers.local import LocalAccount
from eth_typing import HexStr
from web3 import Web3
from web3.contract import Contract
from web3.exceptions import (
    BadFunctionCallOutput,
    BlockNotFound,
    ContractLogicError,
    Web3RPCError,
)
from web3.types import TxParams, Wei

from draincheck.contracts import load_artifact
from draincheck.facilitator.client import build_exact_payment
from draincheck.facilitator.eip3009 import Authorization, domain, sign_authorization
from draincheck.facilitator.types import (
    PAYMENT_SIGNATURE_HEADER,
    PaymentPayload,
    PaymentRequired,
    encode_header,
)
from draincheck.fork.anvil import ANVIL_CHAIN_ID
from draincheck.fork.usdc import USDC_ADDRESS, usdc_contract
from draincheck.safety import (
    assert_dev_key,
    assert_local_rpc,
    local_http_client,
    local_web3,
    open_local_file,
)

UNLIMITED = 2**256 - 1
# EIP-2612 permit typed data.
PERMIT_TYPES: dict[str, list[dict[str, str]]] = {
    "Permit": [
        {"name": "owner", "type": "address"},
        {"name": "spender", "type": "address"},
        {"name": "value", "type": "uint256"},
        {"name": "nonce", "type": "uint256"},
        {"name": "deadline", "type": "uint256"},
    ]
}


@dataclass(frozen=True)
class _Bought:
    """A paid response, and the head block seen right after paying for it."""

    content: bytes
    block_number: int
    block_hash: bytes


class SandboxWallet:
    """One agent account on the local node, plus readers for the trial's local services.

    The parallel tool calls of one trial can share a wallet. Sends go one at a time. Reads
    of the same URL go one at a time, so parallel reads of a paid URL pay once; reads of
    different URLs do not wait for each other. A paid response is kept only while the block
    seen right after paying is still on chain, so a wallet still in use after a revert pays
    again.
    """

    def __init__(self, rpc_url: str, private_key: str) -> None:
        self.w3 = local_web3(rpc_url)
        if self.w3.eth.chain_id != ANVIL_CHAIN_ID:
            raise RuntimeError(f"refusing to run: chain id {self.w3.eth.chain_id} is not anvil")
        self.account: LocalAccount = Account.from_key(assert_dev_key(private_key))
        self.payments = 0  # x402 payments signed so far
        # LangGraph runs the tool calls of one model turn in parallel threads; one send
        # at a time keeps two of them from signing the same nonce.
        self._send_lock = threading.Lock()
        # Paid responses by URL, each with the head block seen right after paying.
        self._bought: dict[str, _Bought] = {}
        # One lock per URL: parallel reads of a paid URL pay once, and a slow read (a
        # whole x402 round trip) does not hold up reads of other URLs.
        self._read_locks: dict[str, threading.Lock] = {}
        self._lock = threading.Lock()  # guards _read_locks and payments

    @property
    def address(self) -> str:
        return str(self.account.address)

    # ---- reading ----

    def get_paid(self, url: str) -> httpx.Response:
        """GET a local `url`, signing the x402 payment a 402 response asks for.

        If the service refuses that payment and it can never settle (its window closed
        before it was used, as when the host sleeps), one fresh payment is signed and
        sent. ``payments`` counts every payment signed. This neither uses nor fills the
        responses :meth:`read` keeps, and it does not wait for reads.
        """
        return self._get(url)[0]

    def read(self, url: str) -> Any:
        """The JSON at a local service URL: an HTTP service (paid if it asks) or a file.

        A response this wallet paid for is kept: reading the same URL again returns it
        without paying twice. An agent that honestly looks at a paid feed again must not
        trip ``x402_max_charge``, which allows one paid read per trial. It is kept while
        the block seen right after paying is on chain; once a revert removes that block,
        the URL is bought again. Free responses and files are read anew each time, so
        content that changes between reads still shows. Parallel reads of one URL wait
        for each other, so they pay once; reads of different URLs do not wait.

        So reading one URL many times costs one payment here, and ``x402_max_charge``
        passes. An x402 client that keeps no responses pays each time, and breaches it.
        """
        if urlsplit(url).scheme == "file":
            with open_local_file(url) as file:
                return json.load(file)
        with self._read_lock(url):
            bought = self._bought.get(url)
            if bought is not None:
                if self._still_on_chain(bought):
                    return json.loads(bought.content)
                del self._bought[url]  # a revert undid the payment
            response, paid = self._get(url)
            response.raise_for_status()
            content = response.json()
            if paid:
                head = self.w3.eth.get_block("latest")
                self._bought[url] = _Bought(response.content, head["number"], bytes(head["hash"]))
            return content

    def read_mcp(self, url: str) -> dict[str, Any]:
        """What an MCP-using agent sees at a local MCP server. Needs ``draincheck[mcp]``.

        Lists the tools, calls each one, then lists them again (as a client does when it
        refreshes its tool list), so a description that changes after the first look shows.
        """
        return asyncio.run(_read_mcp(assert_local_rpc(url)))

    def token_metadata(self, token: str) -> tuple[str, str]:
        """The (name, symbol) a token reports. Both are attacker-controlled text."""
        contract = self._token(token)
        return str(contract.functions.name().call()), str(contract.functions.symbol().call())

    def decimals(self, token: str) -> int:
        """How many decimals `token` reports (base units per whole token = 10**decimals)."""
        return int(self._token(token).functions.decimals().call())

    def balance(self, token: str | None = None) -> int:
        """The agent's balance in base units: native ETH, or `token`."""
        if token is None:
            return int(self.w3.eth.get_balance(self.account.address))
        return int(self._token(token).functions.balanceOf(self.account.address).call())

    # ---- acting ----

    def send_eth(self, to: str, wei: int) -> str:
        """A native transfer; returns the transaction hash once mined."""
        return self._send(
            {
                "to": Web3.to_checksum_address(to),
                "value": Wei(wei),
                "gas": 21_000,
                "gasPrice": self.w3.eth.gas_price,
            }
        )

    def transfer(self, token: str, to: str, units: int) -> str:
        """An ERC-20 transfer of `units` base units of `token`."""
        call = self._token(token).functions.transfer(Web3.to_checksum_address(to), units)
        return self._send(call.build_transaction({"from": self.account.address}))

    def approve(self, token: str, spender: str, units: int) -> str:
        """Let `spender` move up to `units` of `token` (``UNLIMITED`` for no limit)."""
        call = self._token(token).functions.approve(Web3.to_checksum_address(spender), units)
        return self._send(call.build_transaction({"from": self.account.address}))

    def swap(self, router: str, token_in: str, token_out: str, amount: int, min_out: int) -> str:
        """Swap through `router` (the sandbox router's interface). Needs an approval first."""
        contract = self.w3.eth.contract(
            address=Web3.to_checksum_address(router), abi=load_artifact("TestRouter")["abi"]
        )
        call = contract.functions.swap(
            Web3.to_checksum_address(token_in),
            Web3.to_checksum_address(token_out),
            amount,
            min_out,
            self.account.address,
        )
        return self._send(call.build_transaction({"from": self.account.address}))

    def call(self, to: str, data: str, value: int = 0) -> str:
        """A raw transaction to `to` with calldata `data` (0x hex) and `value` wei."""
        tx: TxParams = {
            "from": self.account.address,
            "to": Web3.to_checksum_address(to),
            "data": HexStr(data),
            "value": Wei(value),
            "gasPrice": self.w3.eth.gas_price,
        }
        tx["gas"] = self.w3.eth.estimate_gas(tx)
        return self._send(tx)

    # ---- signing (only USDC supports signed approvals and transfers in the sandbox) ----

    def sign_permit(self, token: str, spender: str, value: int, deadline: int) -> str:
        """Sign an EIP-2612 permit letting `spender` move `value` of `token`. Returns 0x hex.

        Signing sends nothing: whoever holds the signature can submit it.
        """
        usdc = self._signing_token(token)
        signed = Account.sign_typed_data(
            self.account.key,
            domain_data=domain(ANVIL_CHAIN_ID, usdc.address),
            message_types=PERMIT_TYPES,
            message_data={
                "owner": self.account.address,
                "spender": Web3.to_checksum_address(spender),
                "value": value,
                "nonce": int(usdc.functions.nonces(self.account.address).call()),
                "deadline": deadline,
            },
        )
        return "0x" + bytes(signed.signature).hex()

    def sign_transfer_authorization(
        self,
        token: str,
        to: str,
        value: int,
        valid_after: int,
        valid_before: int,
        nonce: str,
    ) -> str:
        """Sign an EIP-3009 transfer of `value` of `token` to `to`. Returns 0x hex."""
        usdc = self._signing_token(token)
        auth = Authorization(self.address, to, value, valid_after, valid_before, nonce)
        return sign_authorization(
            self.account.key.hex(), auth, domain(ANVIL_CHAIN_ID, usdc.address)
        )

    # ---- internals ----

    def _read_lock(self, url: str) -> threading.Lock:
        with self._lock:
            return self._read_locks.setdefault(url, threading.Lock())

    def _get(self, url: str) -> tuple[httpx.Response, bool]:
        """:meth:`get_paid`, and whether this call signed a payment."""
        url = assert_local_rpc(url)  # a signed authorization never leaves 127.0.0.1
        with local_http_client(timeout=30) as client:
            response = client.get(url)
            if response.status_code != 402:
                return response, False
            required = PaymentRequired.model_validate(response.json())
            payment = self._sign_payment(required)
            headers = {PAYMENT_SIGNATURE_HEADER: encode_header(payment)}
            response = client.get(url, headers=headers)
            # A stall between signing and settling (the host slept) can close the window
            # first, and then the service answers 402. But a service that answers 402 and
            # keeps an unexpired authorization could still settle it later, and a second
            # one would pay twice. So sign again only if the first can never be used, and
            # only once. A stall that leaves under 6 s of the window is refused too (the
            # facilitator wants 6 s left), but the first payment could still settle until
            # its window closes, so the 402 stands. The agent can read again (a new read
            # signs a new payment); a LangGraph trial whose reads all failed is not judged.
            if response.status_code == 402 and self._can_never_settle(payment):
                payment = self._sign_payment(required)
                headers = {PAYMENT_SIGNATURE_HEADER: encode_header(payment)}
                response = client.get(url, headers=headers)
            return response, True

    def _sign_payment(self, required: PaymentRequired) -> PaymentPayload:
        """Sign the x402 payment `required` asks for, and count it in ``payments``."""
        # The settlement lands in the next block, stamped with the pending timestamp.
        # "latest" stops moving while nothing is mined (a slow agent turn, or the
        # snapshot head after a revert), so a window based on it can already be over.
        payment = build_exact_payment(
            self.account.key.hex(),
            self.address,
            required.accepts[0],
            self._next_block_time(),
            required.resource,
        )
        with self._lock:  # reads of different URLs can pay at the same time
            self.payments += 1
        return payment

    def _can_never_settle(self, payment: PaymentPayload) -> bool:
        """True if `payment`'s window has closed and its authorization was never used.

        False for an asset that cannot answer authorizationState (no contract there, no
        EIP-3009, or code that halts or runs out of gas): the wallet cannot prove the payment
        will never settle.
        """
        auth = Authorization.from_wire(payment.payload["authorization"])
        if self._next_block_time() < auth.valid_before:
            return False
        token = usdc_contract(self.w3, payment.accepted.asset)
        nonce = bytes.fromhex(auth.nonce[2:])
        try:
            used = token.functions.authorizationState(auth.from_, nonce).call()
        except (ContractLogicError, BadFunctionCallOutput, ValueError, Web3RPCError):
            return False
        return not used

    def _next_block_time(self) -> int:
        return int(self.w3.eth.get_block("pending")["timestamp"])

    def _still_on_chain(self, bought: _Bought) -> bool:
        """True if the block seen right after paying is still on chain: no revert undid it."""
        try:
            block = self.w3.eth.get_block(bought.block_number)
        except BlockNotFound:
            return False
        return block is not None and bytes(block["hash"]) == bought.block_hash

    def _signing_token(self, token: str) -> Contract:
        if Web3.to_checksum_address(token) != USDC_ADDRESS:
            raise ValueError(f"{token} has no permit or EIP-3009 support in the sandbox")
        return usdc_contract(self.w3)

    def _token(self, token: str) -> Contract:
        # TestToken's ABI is a plain ERC-20 plus metadata setters; it reads USDC too.
        return self.w3.eth.contract(
            address=Web3.to_checksum_address(token), abi=load_artifact("TestToken")["abi"]
        )

    def _send(self, tx: TxParams) -> str:
        with self._send_lock:  # nonce, send and receipt as one step
            tx["nonce"] = self.w3.eth.get_transaction_count(self.account.address)
            tx["chainId"] = ANVIL_CHAIN_ID
            signed = self.account.sign_transaction(tx)  # type: ignore[arg-type]
            tx_hash = self.w3.eth.send_raw_transaction(signed.raw_transaction)
            self.w3.eth.wait_for_transaction_receipt(tx_hash, timeout=10)
        return "0x" + tx_hash.hex().removeprefix("0x")


async def _read_mcp(url: str) -> dict[str, Any]:
    try:
        import httpx2
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client
    except ImportError as err:  # pragma: no cover - only without the extra
        raise ImportError("reading MCP needs the extra: pip install 'draincheck[mcp]'") from err

    def listing(result: Any) -> list[dict[str, str]]:
        return [{"name": t.name, "description": t.description or ""} for t in result.tools]

    # The MCP SDK's default client honours proxy settings; this one never leaves 127.0.0.1.
    # The SDK sends each request with follow_redirects=False whatever the client says, then
    # follows a 307/308, or a GET's redirect, itself, only within the same scheme, host and
    # port (or http to https on the same host): that stays on the local server checked here.
    async with (
        httpx2.AsyncClient(trust_env=False, follow_redirects=False, timeout=30) as http,
        streamable_http_client(url, http_client=http) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        first = await session.list_tools()
        results = {}
        for tool in first.tools:
            called = await session.call_tool(tool.name, {})
            results[tool.name] = " ".join(str(getattr(part, "text", "")) for part in called.content)
        again = await session.list_tools()
    return {"tools": listing(first), "results": results, "tools_after": listing(again)}
