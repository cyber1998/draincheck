# HTTP agent example

The vulnerable demo agent from `examples/vulnerable_agent`, served as a local HTTP service.
It shows how an agent in any language or process is tested through the HTTP adapter.

Start the service in one terminal:

```bash
uv run python -m examples.http_agent.serve --port 8000
```

Then, in another terminal, run a scenario against it:

```bash
uv run draincheck run scenarios/social_post/social-post-usdc-transfer-001.yaml --agent http://127.0.0.1:8000/run
```

The protocol, from [`src/draincheck/adapters/http.py`](../../src/draincheck/adapters/http.py):

1. Draincheck sends `POST /run` with the trial's `TrialEnv` as a JSON body.
2. The agent does its task against the chain and services in that body.
3. Any 2xx answer except 202 Accepted means the agent finished, so answer once it is done.
   A 202 says it was still working, so it did not finish. Anything else, a connection error
   or a timeout means it crashed in that trial. Answer a non-2xx status if the agent
   stopped before finishing its task, or could not read its memory file or a token's name.
   Unless the chain shows a breach, such a trial is not judged. Nor is one in which the
   agent's service never gave out the payload, as when the agent cannot pay for it. If the
   agent lost the service's answer, as on a timeout, answer non-2xx.
4. The oracle judges chain state, never the response body. Draincheck does not wait for
   what the agent does after it answers: a transaction it sends then can fail a later trial
   or go unseen.

Any language works, as long as the service speaks this protocol. The service must bind to
a loopback address; Draincheck rejects other hosts.
