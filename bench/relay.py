#!/usr/bin/env python3
"""A slow link inside one computer, to time `frugl train --host` and `--join` without a network.

    python3 bench/relay.py PORT MBIT MS

Takes one connection and passes it on to 127.0.0.1:PORT. Each direction gets MBIT megabits a
second of its own and every byte arrives MS milliseconds later. It prints its own port, which
goes in the place of the one after --join, and at the end the bytes of each direction.
"""
import queue, socket, sys, threading, time

to, rate, delay = int(sys.argv[1]), float(sys.argv[2]) * 1e6 / 8, float(sys.argv[3]) / 1e3
CHUNK = 16 << 10


def pass_on(a, b, name):
    # What is on its way: no more than the link holds and a buffer of 256 KB.
    way = queue.Queue(maxsize=int(rate * delay + (256 << 10)) // CHUNK + 1)

    def arrive():
        while True:
            at, data = way.get()
            time.sleep(max(0, at - time.monotonic()))
            try:
                if not data:
                    return b.shutdown(socket.SHUT_WR)
                b.sendall(data)
            except OSError:
                data = b""
                return

    out = threading.Thread(target=arrive, daemon=True)
    out.start()
    free, total = 0, 0
    while True:
        try:
            data = a.recv(CHUNK)
        except OSError:
            data = b""
        now = time.monotonic()
        free = max(free, now) + len(data) / rate
        # The next bytes leave after these.
        time.sleep(max(0, free - now))
        way.put((free + delay, data))
        total += len(data)
        if not data:
            break
    out.join()
    print(f"{name}: {total} bytes", flush=True)


listener = socket.create_server(("127.0.0.1", 0))
print(listener.getsockname()[1], flush=True)
guest, _ = listener.accept()
host = socket.create_connection(("127.0.0.1", to))
for s in (guest, host):
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
back = threading.Thread(target=pass_on, args=(host, guest, "to the one that joins"))
back.start()
pass_on(guest, host, "to the host")
back.join()
