"""Least-connections TCP splitter: one local port in front of several model-server ports (e.g. one single-GPU vLLM
per GPU). Each new connection goes to the backend with the fewest open connections (ties: the next in turn), or the next one
if it refuses; bytes are piped both ways untouched, half-closes included.

2026-11-13: was round-robin. An agent keeps one keep-alive connection for its whole try, so round-robin drifted to
5/4/17/14 connections over 4 GPUs: two GPUs at 92% KV with requests waiting, two nearly idle.

usage: python -I kits/swe-agent/remote/tcp_balance.py <listen_port> <backend_port> [<backend_port> ...]
"""
import asyncio
import sys


async def pipe(reader, writer, other):
    """Copy until EOF, then pass the EOF on as a half-close: the other direction stays open. 2026-11-15: this closed
    both directions at the first EOF, and `docker run` (which half-closes once its request is sent, then reads the
    container's output) got no output through the balancer: every outside test try failed its image probe.
    An error (a reset, a tunnel gone) closes both directions, so the other one cannot wait forever."""
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
        if writer.can_write_eof():
            writer.write_eof()
    except Exception:
        writer.close()
        other.close()


async def main(listen, backends):
    open_conns = {b: 0 for b in backends}
    # strong references to the running handlers: asyncio's stream protocol drops its own when a connection is lost, and
    # on 2026-11-15 handlers were garbage-collected mid-copy during tunnel drops ("Task was destroyed but it is pending",
    # then "cannot reuse already awaited coroutine", 76 times in an hour)
    live = set()
    turn = [0]

    def ranked():
        n = len(backends)
        order = [backends[(turn[0] + i) % n] for i in range(n)]
        turn[0] = (turn[0] + 1) % n
        return sorted(order, key=lambda b: open_conns[b])     # stable: ties keep the turn order

    async def connect(cr, cw):
        # a backend that refuses (an ssh tunnel reopening, a server restarting) is skipped for the next one: on
        # 2026-11-15 a few seconds without the Docker tunnel failed every queued Kaggle try at once
        for b in ranked():
            try:
                br, bw = await asyncio.open_connection("127.0.0.1", b)
                break
            except OSError:
                continue
        else:
            cw.close()
            return
        open_conns[b] += 1
        try:
            await asyncio.gather(pipe(cr, bw, cw), pipe(br, cw, bw))
        finally:
            for w in (bw, cw):
                w.close()
            open_conns[b] -= 1

    async def handle(cr, cw):
        me = asyncio.current_task()
        live.add(me)
        try:
            await connect(cr, cw)
        finally:
            live.discard(me)

    server = await asyncio.start_server(handle, "127.0.0.1", listen)
    print(f"tcp_balance :{listen} -> {backends} (least connections)", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]), [int(p) for p in sys.argv[2:]]))
