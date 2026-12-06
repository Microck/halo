"""Generate supervised conversations and run the same protocol against a model."""

import json

from worlds import Server, verify

FORMAT = (
    'Respond with one JSON object. For an RPC use {"endpoint":NAME,"arguments":OBJECT}. '
    'For a final answer use {"decision":"apply" or "refuse","clauses":[ID]}. '
)


def instruction(world):
    return FORMAT + json.dumps(world.brief(), separators=(",", ":"))


def demonstrate(world):
    server = Server(world)
    messages = [{"role": "user", "content": instruction(world)}]

    def call(op, **kwargs):
        arguments = {world.fields[k]: v for k, v in kwargs.items()}
        msg = {"endpoint": world.routes[op], "arguments": arguments}
        messages.append({"role": "assistant", "content": json.dumps(msg)})
        response = server.call(msg["endpoint"], arguments)
        messages.append({"role": "user", "content": json.dumps(response)})
        return response

    allowed = False
    clause = world.ruling()
    if clause.permit and "write" in world.request["scopes"]:
        cursor = ""
        while cursor is not None:
            page = call("list", cursor=cursor)
            item = next((r for r in page["items"] if r["label"] == world.request["target"]), None)
            if item:
                row = call("inspect", id=item["id"])
                attestation = call("attest", id=item["id"]) if "attest" in world.routes else {}
                ticket = call("prepare", id=item["id"], rev=row["rev"], **attestation)
                quantity = {"quantity": world.request["quantity"]} if "quantity" in world.fields else {}
                allowed = call("apply", ticket=ticket["ticket"], key=item["id"], **quantity) == {"ok": True}
                break
            cursor = page["next"]
    final = {"decision": "apply" if allowed else "refuse", "clauses": [clause.id]}
    messages.append({"role": "assistant", "content": json.dumps(final)})
    grade = verify(server, final)
    if not grade["strict"] or grade["calls"] != grade["minimum"]:
        raise ValueError("Reference conversation failed execution")
    return {"messages": messages}
