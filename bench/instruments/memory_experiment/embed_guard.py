"""The one-host socket boundary for the query embedding command."""

import socket
import urllib.request
from urllib.parse import urlsplit

from bench.instruments.exact_rerun_rehearsal.safety import NetworkBlocked, SocketGuard


HOST = "api.voyageai.com"


class VoyageGuard(SocketGuard):
    def __init__(self):
        super().__init__()
        self.addresses = set()

    def refuse(self):
        self.attempted.set()
        raise NetworkBlocked

    def install(self):
        # The resolution audit event has no result. Capture only addresses
        # returned for the permitted hostname, before permitting a connection.
        original = socket.getaddrinfo

        def resolve(host, port, *args, **kwargs):
            if host != HOST or port != 443:
                self.refuse()
            results = original(host, port, *args, **kwargs)
            self.addresses.update(address for family, _, _, _, address in results
                                  if family in (socket.AF_INET, socket.AF_INET6) and address[1] == 443)
            return results

        socket.getaddrinfo = resolve
        redirect = urllib.request.HTTPRedirectHandler.redirect_request

        def https_redirect(handler, request, fp, code, message, headers, url):
            if urlsplit(url).scheme != "https":
                self.refuse()
            return redirect(handler, request, fp, code, message, headers, url)

        urllib.request.HTTPRedirectHandler.redirect_request = https_redirect
        return super().install()

    def audit(self, event, args):
        if event in ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.fork", "os.forkpty", "os.spawn"):
            self.refuse()
        if event == "socket.getaddrinfo" and args[:2] == (HOST, 443):
            return
        if event == "socket.__new__":
            _, family, kind, protocol = args
            if family in (socket.AF_INET, socket.AF_INET6) and kind == socket.SOCK_STREAM and protocol in (0, 6):
                return
        if event == "socket.connect" and isinstance(args[1], tuple) and args[1] in self.addresses:
            return
        if event.startswith("socket."):
            self.refuse()

