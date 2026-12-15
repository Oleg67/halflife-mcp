"""MCP server (stdio) + small CLI.

    halflife-mcp                      serve over stdio (what MCP clients launch)
    halflife-mcp serve --http [--port 8765]
                                      serve over HTTP at http://127.0.0.1:8765/mcp, for local
                                      clients that connect by URL. No authentication: it only
                                      binds to loopback unless --allow-network is given.
    halflife-mcp stats                counts per scope / kind / status, data location
    halflife-mcp brief [--scope S]
    halflife-mcp recall "<query>" [--scope S]
    halflife-mcp maintain             archive faded memories, delete expired traces
    halflife-mcp rebuild              delete the index and rebuild it from the files
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Annotated, Any, Callable

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from . import recall as _recall
from .store import KINDS, Store, scope_dir_name, scope_key

Scope = Annotated[str | None, Field(
    description="Absolute project path (normalized to its git root), or omit / 'global' for "
                "memories that apply everywhere. Project scopes include global memories.")]
MemoryId = Annotated[str, Field(
    description="Memory id as returned by recall, brief or list, e.g. 'global/use-uv-not-pip'.")]

INSTRUCTIONS = """\
Long-term memory that persists across conversations on this computer. Five kinds:
preference (how the user likes things done), procedural (workflows that worked), fact
(durable facts not derivable from code or docs), episodic (what happened in a past task),
trace (short-lived log of files/commands, for resuming work).

Scope: pass the absolute project/workspace path as `scope` when working in a project (it
is normalized to the git root); omit it or use "global" for things that apply everywhere.
Project queries always include global memories.

When to use:
- Start of a non-trivial task: call memory_brief (preferences + procedures always apply),
  then memory_recall with a short description of the task.
- Treat memories as context, not authority: the current user request and the actual
  code/docs win. Verify facts before relying on them.
- When the user states a preference or corrects you: memory_remember right away
  (kind=preference, scope global unless project-specific).
- When you infer something the user did not say: memory_remember with provisional=true; it
  stays hidden until confirmed later.
- When a memory turned out useful or was confirmed: memory_reinforce.
- When a memory is wrong or outdated: memory_remember the correction with contradicts=<old id>
  (the old one is retired, not deleted).
- A result with `contradictions` is part of a correction: it lists the other side (what it
  replaced, what replaced it, or an unconfirmed challenge) with status and date. Use the
  active side; mention the conflict if it matters for the task.
- `already_returned`: this server gave you the same text earlier (it may have left your
  context since, so the text is included again). `updated_since_returned`: the text changed
  since you last saw it; use the new version, not the one you remember.
- End of a substantive task: one kind=episodic memory: goal, what was done, decisions,
  open items. Pointers (paths, URLs) rather than copies.
- When the user asks you to forget something: memory_forget (permanent).
Never store secrets, credentials, raw transcripts or unnecessary personal data; such writes
are refused.
"""


def create_server(get_store: Callable[[], Store], track_returns: bool = False) -> MCPServer:
    """track_returns: flag memories already returned by this process. Right for stdio (one
    process per client session); wrong for HTTP, where one process serves every client."""
    mcp = MCPServer("halflife", instructions=INSTRUCTIONS)
    ro = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                         open_world_hint=False)
    write = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False,
                            open_world_hint=False)
    maintained = False
    # memory id -> digest of the text last returned to (or written by) the client. MCP has no
    # stable per-connection session, so this is per process.
    seen: dict[str, str] | None = {} if track_returns else None

    def write_store() -> Store:
        """The store for write tools. The first write runs maintenance (archive faded
        memories, expire old traces), so read tools never move or delete memory files."""
        nonlocal maintained
        store = get_store()
        if not maintained:
            store.maintain()
            maintained = True
        return store

    @mcp.tool(annotations=ro)
    def memory_brief(scope: Scope = None) -> dict[str, Any]:
        """What to know before starting work: the top preferences (up to 8) and procedures
        (6), the strongest facts (5) and the most recent episodes (3) for this scope (plus
        global). Bodies are clipped; use memory_get for a full memory."""
        return _recall.brief(get_store(), scope, seen)

    @mcp.tool(annotations=ro)
    def memory_recall(
            query: Annotated[str, Field(description="Short description of the task or question; "
                                        "names of files, tools and projects help.")],
            scope: Scope = None,
            k: Annotated[int, Field(description="Maximum number of results.")] = 5,
            kinds: Annotated[list[str] | None, Field(
                description="Memory kinds to search (preference, procedural, fact, episodic, "
                            "trace). Default: all except trace.")] = None,
            include_provisional: Annotated[bool, Field(
                description="Also return unconfirmed (provisional) memories.")] = False) -> dict[str, Any]:
        """Search memory with hybrid keyword + vector + graph ranking. `query`: a short
        description of the task or question (names of files, tools and projects help).
        `kinds` defaults to all except trace. Returns the best matches, best first, with the
        signals that found them, and both sides of any correction (contradictions).
        Read-only."""
        hits = _recall.recall(get_store(), query, scope, k, kinds, include_provisional,
                              seen=seen)
        return {"query": query, "scope": scope_key(scope), "results": hits}

    @mcp.tool(annotations=write)
    def memory_remember(
            kind: Annotated[str, Field(
                description="preference | procedural | fact | episodic | trace")],
            content: Annotated[str, Field(description="The memory itself, short.")],
            scope: Scope = None,
            description: Annotated[str | None, Field(
                description="One keyword-rich line used for matching; defaults to the first "
                            "line of content.")] = None,
            name: Annotated[str | None, Field(
                description="File name slug; generated from the description if omitted.")] = None,
            provisional: Annotated[bool, Field(
                description="True when inferred rather than stated by the user; stays hidden "
                            "until reinforced.")] = False,
            contradicts: Annotated[str | None, Field(
                description="Id of a memory this one replaces; the old one is archived as "
                            "superseded.")] = None,
            entities: Annotated[list[dict] | None, Field(
                description='Things the memory is about: [{"name", "type"}].')] = None,
            relations: Annotated[list[dict] | None, Field(
                description='Relations between those entities: [{"src", "rel", "dst"}].')] = None,
            source: Annotated[str | None, Field(
                description="Where it came from (URL, file path).")] = None,
            confidence: Annotated[float | None, Field(
                description="0-1; defaults by kind and provisional flag.")] = None) -> dict[str, Any]:
        """Store one memory. kind: preference | procedural | fact | episodic | trace.
        content: the memory itself, short (for preference/procedural include why and how to
        apply). description: one keyword-rich line (used for matching; defaults to the first
        line). provisional: true when inferred rather than stated by the user. contradicts:
        id of a memory this one replaces. entities: [{"name", "type"}] for the specific
        files/tools/projects/people/concepts it is about (type: file, repo, tool, library,
        service, person, concept, ticket, command, project, organization). relations:
        [{"src", "rel", "dst"}] between those entities (rel: uses, depends_on, part_of,
        configures, fixed, caused, contradicts, supersedes, related_to, owns, prefers).
        source: where it came from (URL, file path). A near-duplicate reinforces the
        existing memory instead of creating a new one."""
        store = write_store()
        out = store.remember(kind, content, scope, description, name, confidence,
                             provisional, contradicts, entities, relations, source)
        if out["action"] == "created" and seen is not None:    # the client wrote this text
            rec = store.get(out["id"])
            seen[rec["id"]] = store.digest(rec["description"], rec["body"])
        return out

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False,
                                          idempotent_hint=False, open_world_hint=False))
    def memory_reinforce(id: MemoryId) -> dict[str, Any]:
        """A memory was confirmed or proved useful: raises its confidence, resets its decay
        and activates it if provisional."""
        return write_store().reinforce(id)

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True,
                                          idempotent_hint=True, open_world_hint=False))
    def memory_forget(id: MemoryId) -> dict[str, Any]:
        """Permanently delete a memory (file, graph, archived copy, index). Only when the user
        asks to forget something."""
        return write_store().forget(id)

    @mcp.tool(annotations=ro)
    def memory_get(id: MemoryId) -> dict[str, Any]:
        """One memory in full: body, kind, status, confidence, decay strength, scope, source,
        its entities and relations, and both sides of any correction (contradictions). Use
        after recall or brief when the clipped text is not enough. An id like
        '<scope>/_archive/<name>' reads an archived (faded or superseded) memory. Read-only."""
        rec = get_store().get(id)
        if seen is not None:
            seen[rec["id"]] = Store.digest(rec["description"], rec["body"])
        return rec

    @mcp.tool(annotations=ro)
    def memory_list(
            scope: Scope = None,
            kind: Annotated[str | None, Field(
                description="Only this kind (preference, procedural, fact, episodic, "
                            "trace).")] = None,
            status: Annotated[str, Field(description="active | provisional")] = "active",
            limit: Annotated[int, Field(description="Maximum number listed (1-500).")] = 50) -> dict[str, Any]:
        """List memories of a scope (plus global), newest first. status: active |
        provisional. Use when the user asks what you remember."""
        store = get_store()
        store.sync()
        sd = scope_dir_name(scope_key(scope))
        scopes = ["global"] if sd == "global" else [sd, "global"]
        kinds = [kind] if kind in KINDS else None
        rows = sorted(store.rows(scopes, kinds, (status,)),
                      key=lambda r: r["last_reinforced"] or "", reverse=True)
        return {"scope": scope_key(scope), "count": len(rows),
                "memories": [{"id": r["id"], "kind": r["kind"], "status": r["status"],
                              "description": r["description"],
                              "last_reinforced": r["last_reinforced"]}
                             for r in rows[:max(1, min(limit, 500))]]}

    @mcp.tool(annotations=ro)
    def memory_stats() -> dict[str, Any]:
        """Health overview: memory counts per scope, kind and status, the data directory,
        vector/entity/relation counts and whether vector search is on. Takes no arguments. Read-only."""
        store = get_store()
        store.sync()
        return store.stats()

    return mcp


_STORE: Store | None = None


def _is_loopback(host: str) -> bool:
    import ipaddress
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def get_store() -> Store:
    global _STORE
    if _STORE is None:
        _STORE = Store()
        _STORE.sync()
    return _STORE


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="halflife-mcp", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")
    sv = sub.add_parser("serve", help="serve over stdio (default) or local HTTP")
    sv.add_argument("--http", action="store_true", help="Streamable HTTP instead of stdio")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--allow-network", action="store_true",
                    help="allow a non-loopback --host (anyone who can reach it can read and "
                         "change your memory: there is no authentication)")
    sub.add_parser("stats")
    b = sub.add_parser("brief")
    b.add_argument("--scope")
    r = sub.add_parser("recall")
    r.add_argument("query")
    r.add_argument("--scope")
    r.add_argument("-k", type=int, default=5)
    sub.add_parser("maintain")
    sub.add_parser("rebuild")
    a = p.parse_args(argv)
    if a.cmd in (None, "serve"):
        if not getattr(a, "http", False):
            create_server(get_store, track_returns=True).run("stdio")
            return 0
        if not _is_loopback(a.host) and not a.allow_network:
            print(f"refusing to listen on {a.host}: the HTTP mode has no authentication. "
                  "Use the default 127.0.0.1, or pass --allow-network if you really mean it.",
                  file=sys.stderr)
            return 2
        print(f"halflife-mcp: http://{a.host}:{a.port}/mcp (data: {get_store().home})",
              file=sys.stderr)
        create_server(get_store).run("streamable-http", host=a.host, port=a.port)
        return 0
    if a.cmd == "rebuild":
        st = Store()
        st.db.close()
        for suffix in ("", "-wal", "-shm"):
            path = os.path.join(st.home, "index.sqlite3" + suffix)
            if os.path.exists(path):
                os.remove(path)
        out = Store().sync()
    elif a.cmd == "stats":
        out = get_store().stats()
    elif a.cmd == "brief":
        out = _recall.brief(get_store(), a.scope)
    elif a.cmd == "recall":
        out = _recall.recall(get_store(), a.query, a.scope, a.k)
    else:
        out = Store().maintain()
    json.dump(out, sys.stdout, indent=1, ensure_ascii=False, default=str)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
