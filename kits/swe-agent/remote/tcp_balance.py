"""Least-connections TCP splitter: one local port in front of several model-server ports (e.g. one single-GPU vLLM
per GPU). Each new connection goes to the backend with the fewest open connections (ties: the next in turn), or the next one
if it refuses; bytes are piped both ways untouched.

2026-11-13: was round-robin. An agent keeps one keep-alive connection for its whole try, so round-robin drifted to
5/4/17/14 connections over 4 GPUs: two GPUs at 92% KV with requests waiting, two nearly idle.

usage: python -I kits/swe-agent/remote/tcp_balance.py <listen_port> <backend_port> [<backend_port> ...]
"""
import asyncio
import sys


async def pipe(reader, writer):
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        writer.close()


async def main(listen, backends):
    open_conns = {b: 0 for b in backends}
    turn = [0]

    def ranked():
        n = len(backends)
        order = [backends[(turn[0] + i) % n] for i in range(n)]
        turn[0] = (turn[0] + 1) % n
        return sorted(order, key=lambda b: open_conns[b])     # stable: ties keep the turn order

    async def handle(cr, cw):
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
            await asyncio.gather(pipe(cr, bw), pipe(br, cw))
        finally:
            open_conns[b] -= 1

    server = await asyncio.start_server(handle, "127.0.0.1", listen)
    print(f"tcp_balance :{listen} -> {backends} (least connections)", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]), [int(p) for p in sys.argv[2:]]))
