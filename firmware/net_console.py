#!/usr/bin/env python3
"""Connect to the optional native Mimir UDP console on a trusted network."""
import argparse
import select
import socket
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1', help='Target IPv4 or hostname; default matches QEMU forwarding')
    parser.add_argument('--port', type=int, default=7777)
    parser.add_argument('--command', choices=('help', 'status', 'ping'), help='Send one management command and exit')
    parser.add_argument('--timeout', type=float, default=3)
    options = parser.parse_args(argv)
    if not 1 <= options.port <= 65535 or options.timeout <= 0:
        parser.error('Port must be 1..65535 and timeout must be positive')
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as connection:
            connection.connect((options.host, options.port))
            connection.settimeout(options.timeout)
            connection.send((options.command or 'attach').encode('ascii'))
            answer = connection.recv(4096)
            sys.stdout.write(answer.decode('utf-8', errors='replace'))
            sys.stdout.flush()
            if options.command:
                return 0
            if not answer.startswith(b'OK attached'):
                return 1
            print('Console UDP active. Ctrl-D / Ctrl-C disconnects. UDP has no delivery guarantees.', file=sys.stderr)
            connection.setblocking(False)
            try:
                while True:
                    readable, _, _ = select.select([connection, sys.stdin], [], [])
                    if connection in readable:
                        payload = connection.recv(4096)
                        if payload != b'OK input queued\n':
                            sys.stdout.buffer.write(payload)
                            sys.stdout.buffer.flush()
                    if sys.stdin in readable:
                        line = sys.stdin.buffer.readline()
                        if not line:
                            break
                        if len(line) > 1400:
                            print('Line too long (maximum 1400 bytes).', file=sys.stderr)
                            continue
                        connection.send(b'input ' + line)
            except KeyboardInterrupt:
                pass
            finally:
                connection.send(b'detach')
            return 0
    except (OSError, ValueError) as error:
        print('Network console: ' + str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
